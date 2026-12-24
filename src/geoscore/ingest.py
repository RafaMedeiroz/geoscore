"""Ingestão das fontes públicas reais para a pasta de landing.

Baixa, filtra pelo município e grava os arquivos no layout que a camada bronze espera:

    {dest}/cnpj/estabelecimentos/ref=AAAA-MM/Estabelecimentos<N>.csv.gz   (Receita, sem cabeçalho)
    {dest}/cnefe/cnefe_<ibge>.csv.gz                                      (IBGE, com cabeçalho)
    {dest}/censo/basico/setores_basico_<ibge>.csv.gz                      (IBGE, com cabeçalho)
    {dest}/_manifest/<fonte>.json                                         (contagens e origem)

Todos os arquivos de saída são UTF-8, separados por ";" e com todos os campos entre aspas.

Roda em qualquer lugar com Python 3.11+, só com a biblioteca padrão:

    python -m geoscore.ingest --dest /Volumes/main/geoscore/landing            # dentro do Databricks
    python -m geoscore.ingest --dest ./landing --upload-volume /Volumes/...    # local + envio ao Volume
    python -m geoscore.ingest --dest ./landing_smoke --smoke-mb 3              # teste rápido, poucos MB

Decisões:
- O filtro por município acontece aqui, no stream, para que o landing guarde ~5% do país em
  vez dos ~8 GB mensais completos. O CNAE NÃO é filtrado: incluir um setor novo no produto não
  deve exigir baixar tudo de novo.
- Telefones e e-mails são gravados em branco por padrão. O produto não usa esses campos e eles
  são dado pessoal de sócios de pequenas empresas; o layout de 30 colunas é preservado.
- Quebras de linha dentro de campos são trocadas por espaço, o que dispensa `multiLine` no Spark.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
import shutil
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any
from xml.etree import ElementTree

# Compartilhamento público da Receita (Nextcloud). O caminho antigo
# /dados/cnpj/dados_abertos_cnpj/ deixou de existir; a listagem agora é via WebDAV.
RFB_SHARE = "https://arquivos.receitafederal.gov.br/public.php/dav/files/YggdBLfdninEJX9"
IBGE_CNEFE = ("https://ftp.ibge.gov.br/Cadastro_Nacional_de_Enderecos_para_Fins_Estatisticos/"
              "Censo_Demografico_2022/Arquivos_CNEFE/CSV/UF/{uf}.zip")
IBGE_CENSO_DIR = ("https://ftp.ibge.gov.br/Censos/Censo_Demografico_2022/"
                  "Agregados_por_Setores_Censitarios/Agregados_por_Setor_csv/")
USER_AGENT = "Mozilla/5.0 (compatible; geoscore-ingest/0.1)"

SMOKE_FULL_BELOW = 60_000_000   # no modo de teste, arquivos menores que isto são lidos por inteiro

ESTAB_N_COLS = 30
ESTAB_COL_CNAE = 11
ESTAB_COL_UF = 19
ESTAB_COL_MUNICIPIO = 20
ESTAB_COLS_CONTATO = (21, 22, 23, 24, 25, 26, 27)   # ddd/telefone 1 e 2, ddd/fax, e-mail

csv.field_size_limit(10_000_000)


# --------------------------------------------------------------------------- HTTP
def _request(url: str, method: str = "GET", headers: dict | None = None, timeout: int = 120):
    req = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def _retry(fn: Callable, attempts: int = 5, base_wait: float = 3.0):
    for i in range(attempts):
        try:
            return fn()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            if i == attempts - 1:
                raise
            wait = base_wait * 2 ** i
            print(f"    falha de rede ({err}); nova tentativa em {wait:.0f}s", flush=True)
            time.sleep(wait)


def parse_propfind(xml_text: str) -> list[dict]:
    """Entradas de uma resposta WebDAV PROPFIND: nome, tamanho, se é pasta, data de modificação."""
    ns = {"d": "DAV:"}
    out = []
    for resp in ElementTree.fromstring(xml_text).findall("d:response", ns):
        href = resp.findtext("d:href", "", ns)
        size = resp.findtext(".//d:getcontentlength", None, ns)
        out.append({
            "name": href.rstrip("/").rsplit("/", 1)[-1],
            "is_dir": href.endswith("/"),
            "size": int(size) if size else None,
            "modified": resp.findtext(".//d:getlastmodified", None, ns),
        })
    return out[1:]   # a primeira entrada é a própria pasta


def rfb_list(path: str = "") -> list[dict]:
    url = f"{RFB_SHARE}/{path}".rstrip("/") + "/"
    return parse_propfind(_retry(lambda: _request(url, "PROPFIND", {"Depth": "1"}).read().decode("utf-8")))


def resolve_ref(ref: str) -> str:
    """'latest' vira o mês mais recente que já tem os arquivos de estabelecimentos publicados."""
    months = sorted(e["name"] for e in rfb_list() if e["is_dir"] and re.fullmatch(r"\d{4}-\d{2}", e["name"]))
    if ref != "latest":
        if ref not in months:
            raise SystemExit(f"Mês {ref} não existe na Receita. Disponíveis: {months[0]} a {months[-1]}.")
        return ref
    for month in reversed(months):
        if any(e["name"].startswith("Estabelecimentos") for e in rfb_list(month)):
            return month
    raise SystemExit("Nenhum mês com arquivos de estabelecimentos foi encontrado.")


def ibge_find(dir_url: str, pattern: str) -> str:
    """Nome do arquivo mais recente de uma listagem do FTP do IBGE que casa com o padrão."""
    html = _retry(lambda: _request(dir_url).read().decode("utf-8", "replace"))
    names = sorted(set(re.findall(r'href="(' + pattern + r')"', html)))
    if not names:
        raise SystemExit(f"Nenhum arquivo casando com {pattern!r} em {dir_url}")
    return names[-1]


def download(url: str, dest: Path, expected_size: int | None = None) -> Path:
    """Download com retomada: se cair no meio, continua do byte em que parou."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    def attempt():
        have = dest.stat().st_size if dest.exists() else 0
        if expected_size and have == expected_size:
            return
        headers = {"Range": f"bytes={have}-"} if have else {}
        with _request(url, headers=headers, timeout=300) as resp:
            if have and resp.status != 206:      # servidor ignorou o Range: recomeça do zero
                have = 0
            with open(dest, "ab" if have else "wb") as out:
                shutil.copyfileobj(resp, out, 4 * 1024 * 1024)
        if expected_size and dest.stat().st_size != expected_size:
            raise ConnectionError(f"tamanho {dest.stat().st_size} diferente do esperado {expected_size}")

    _retry(attempt)
    return dest


# --------------------------------------------------------------------------- leitura dos ZIPs
def zip_member_stream(zip_path: Path) -> IO[bytes]:
    """Stream binário do primeiro (e único) arquivo dentro do ZIP."""
    zf = zipfile.ZipFile(zip_path)
    return zf.open(zf.namelist()[0])


def partial_zip_member(url: str, n_bytes: int) -> io.BytesIO:
    """Primeiros bytes de um ZIP remoto, já descomprimidos e cortados na última linha inteira.

    Serve ao modo de teste rápido: valida rede, layout e filtro sem baixar gigabytes.
    """
    raw = _retry(lambda: _request(url, headers={"Range": f"bytes=0-{n_bytes - 1}"}).read())
    if raw[:4] != b"PK\x03\x04":
        raise SystemExit(f"{url} não começa com um cabeçalho ZIP")
    method, = struct.unpack("<H", raw[8:10])
    name_len, extra_len = struct.unpack("<HH", raw[26:30])
    body = raw[30 + name_len + extra_len:]
    data = zlib.decompressobj(-15).decompress(body) if method == 8 else body
    return io.BytesIO(data[: data.rfind(b"\n") + 1])


def decoded_lines(stream: Iterable[bytes], encoding: str) -> Iterator[str]:
    """Linhas em texto. Com encoding 'auto', tenta UTF-8 e cai para Latin-1 linha a linha."""
    for raw in stream:
        if encoding != "auto":
            yield raw.decode(encoding, errors="replace")
            continue
        try:
            yield raw.decode("utf-8")
        except UnicodeDecodeError:
            yield raw.decode("latin-1")


def _clean(value: str) -> str:
    return value.replace("\r", " ").replace("\n", " ").replace("\x00", "")


def filter_csv(stream: Iterable[bytes], out_path: Path, match: tuple[int | str, str] | None = None, *,
               encoding: str, has_header: bool, n_cols: int | None = None,
               blank_cols: tuple[int, ...] = (), keep: Callable[[list[str]], bool] | None = None,
               keep_cols: list[str] | None = None) -> dict:
    """Lê um CSV ';' em stream, filtra as linhas e grava em .csv.gz UTF-8.

    `match` mantém as linhas em que a coluna `match[0]` vale `match[1]`. A coluna pode ser uma
    posição ou, havendo cabeçalho, um nome: assim uma mudança de layout na origem vira erro
    explícito em vez de filtro errado. `keep` é um predicado livre sobre a linha, aplicado além
    do `match`. `keep_cols` grava só as colunas listadas (exige cabeçalho).

    Linhas com número de colunas diferente do esperado são contadas e descartadas, nunca
    "consertadas": deslocar colunas em silêncio seria pior do que perder a linha.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".parcial")
    stats = {"lidas": 0, "mantidas": 0, "malformadas": 0}
    reader = csv.reader(decoded_lines(stream, encoding), delimiter=";", quotechar='"')
    col, wanted = match if match else (None, None)
    project = None
    with gzip.open(tmp, "wt", encoding="utf-8", newline="", compresslevel=6) as gz:
        writer = csv.writer(gz, delimiter=";", quotechar='"', quoting=csv.QUOTE_ALL, lineterminator="\n")
        if has_header:
            header = [_clean(c).strip() for c in next(reader)]
            n_cols = n_cols or len(header)
            missing = [c for c in ([col] if isinstance(col, str) else []) + (keep_cols or []) if c not in header]
            if missing:
                raise SystemExit(f"Coluna(s) {missing} não existe(m) mais no arquivo de origem. Cabeçalho: {header}")
            if isinstance(col, str):
                col = header.index(col)
            if keep_cols:
                project = [header.index(c) for c in keep_cols]
            writer.writerow([header[i] for i in project] if project else header)
        if isinstance(col, str) or (keep_cols and not has_header):
            raise ValueError("filtro ou projeção por nome de coluna exige arquivo com cabeçalho")
        for row in reader:
            stats["lidas"] += 1
            if n_cols and len(row) != n_cols:
                stats["malformadas"] += 1
                continue
            if col is not None and row[col] != wanted:
                continue
            if keep is not None and not keep(row):
                continue
            row = [_clean(v) for v in row]
            for i in blank_cols:
                row[i] = ""
            writer.writerow([row[i] for i in project] if project else row)
            stats["mantidas"] += 1
    tmp.replace(out_path)     # só aparece com o nome final depois de completo
    return stats


# --------------------------------------------------------------------------- manifesto
class Manifest:
    """Registro do que já foi ingerido, para tornar a execução idempotente e auditável."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.data = json.loads(path.read_text()) if path.exists() else {"arquivos": {}}

    def done(self, key: str, signature: dict, output: Path) -> bool:
        entry = self.data["arquivos"].get(key)
        return bool(entry) and entry["origem"] == signature and output.exists()

    def record(self, key: str, signature: dict, output: Path, stats: dict) -> None:
        with self.lock:
            self.data["arquivos"][key] = {
                "origem": signature, "saida": str(output), "bytes_saida": output.stat().st_size,
                "ingerido_em": datetime.now(UTC).isoformat(timespec="seconds"), **stats,
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False))


# --------------------------------------------------------------------------- fontes
def _source_stream(url: str, size: int | None, workdir: Path, smoke_bytes: int | None):
    """Stream do conteúdo do ZIP e uma função de limpeza do arquivo temporário."""
    if smoke_bytes and (size is None or size > SMOKE_FULL_BELOW):   # arquivo pequeno: baixa inteiro
        return partial_zip_member(url, smoke_bytes), lambda: None
    zip_path = download(url, workdir / url.rsplit("/", 1)[-1], size)
    return zip_member_stream(zip_path), lambda: zip_path.unlink(missing_ok=True)


def _run(label: str, key: str, url: str, size: int | None, signature: dict, out: Path, manifest: Manifest,
         workdir: Path, smoke_bytes: int | None, **filter_kwargs) -> dict | None:
    if manifest.done(key, signature, out):
        print(f"  {label}: já ingerido, pulando", flush=True)
        return None
    t0 = time.time()
    mb = f"{size / 1e6:,.0f} MB" if size else "tamanho desconhecido"
    partial = bool(smoke_bytes) and (size is None or size > SMOKE_FULL_BELOW)
    amostra = f"amostra de {(smoke_bytes or 0) // 1_000_000} MB de {mb}" if partial else mb
    print(f"  {label}: {amostra} ...", flush=True)
    stream, cleanup = _source_stream(url, size, workdir, smoke_bytes)
    try:
        stats = filter_csv(stream, out, **filter_kwargs)
    finally:
        cleanup()
    manifest.record(key, signature, out, {**stats, "amostra": partial})
    print(f"    {stats['lidas']:,} lidas, {stats['mantidas']:,} mantidas, {stats['malformadas']:,} malformadas "
          f"em {time.time() - t0:.0f}s -> {out.name} ({out.stat().st_size / 1e6:,.1f} MB)", flush=True)
    return stats


def ingest_cnpj(dest: Path, ref: str, tom: str, parts: set[int], keep_contact: bool,
                workdir: Path, smoke_bytes: int | None, uf: str | None = None,
                cnaes: set[str] | None = None, workers: int = 1) -> None:
    """Estabelecimentos da Receita. Dois recortes:

    - município (padrão): todas as linhas do município `tom`, de qualquer CNAE;
    - estado: linhas da UF cujo CNAE principal está em `cnaes`. É o recorte para estudar
      algumas categorias no estado inteiro.
    """
    month = resolve_ref(ref)
    if uf:
        cnaes = cnaes or set()
        match = (ESTAB_COL_UF, uf)
        keep = lambda row: row[ESTAB_COL_CNAE] in cnaes  # noqa: E731
        scope = {"uf": uf, "cnaes": sorted(cnaes)}
        print(f"\n▸ Receita · estabelecimentos · referência {month} · UF {uf} · CNAEs {sorted(cnaes)}", flush=True)
    else:
        match, keep, scope = (ESTAB_COL_MUNICIPIO, tom), None, {"municipio": tom}
        print(f"\n▸ Receita · estabelecimentos · referência {month} · município {tom}", flush=True)
    files = {e["name"]: e for e in rfb_list(month) if re.fullmatch(r"Estabelecimentos\d+\.zip", e["name"])}
    if not files:
        raise SystemExit(f"Mês {month} ainda não tem arquivos de estabelecimentos.")
    manifest = Manifest(dest / "_manifest" / f"cnpj_ref={month}.json")

    def part_number(name: str) -> int:
        found = re.search(r"\d+", name)
        if found is None:
            raise ValueError(f"Arquivo sem número de parte: {name}")
        return int(found.group())

    def one(name: str) -> None:
        n = part_number(name)
        entry = files[name]
        _run(name, name, f"{RFB_SHARE}/{month}/{name}", entry["size"],
             {"tamanho": entry["size"], "modificado": entry["modified"], "contato": keep_contact, **scope},
             dest / "cnpj" / "estabelecimentos" / f"ref={month}" / f"Estabelecimentos{n}.csv.gz",
             manifest, workdir, smoke_bytes, match=match, keep=keep,
             encoding="latin-1", has_header=False, n_cols=ESTAB_N_COLS,
             blank_cols=() if keep_contact else ESTAB_COLS_CONTATO)

    names = [n for n in sorted(files, key=part_number) if not parts or part_number(n) in parts]
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, names))      # list() propaga qualquer exceção
    else:
        for name in names:
            one(name)


# Colunas do CNEFE que o pipeline usa. No recorte estadual só elas são gravadas.
CNEFE_COLS = ["COD_MUNICIPIO", "COD_SETOR", "CEP", "NUM_ENDERECO", "LATITUDE", "LONGITUDE", "NV_GEO_COORD",
              "COD_ESPECIE"]


def ingest_cnefe(dest: Path, uf: str, ibge: str | None, workdir: Path, smoke_bytes: int | None) -> None:
    """CNEFE da UF. Com `ibge`, só o município; sem ele, o estado inteiro com as colunas essenciais."""
    print(f"\n▸ IBGE · CNEFE {uf} · {'município ' + ibge if ibge else 'estado inteiro'}", flush=True)
    url = IBGE_CNEFE.format(uf=uf)
    head = _retry(lambda: _request(url, "HEAD"))
    size = int(head.headers["Content-Length"])
    scope = ibge or uf
    _run(f"{uf}.zip", f"cnefe_{uf}_{scope}", url, size,
         {"tamanho": size, "modificado": head.headers.get("Last-Modified"), "recorte": scope},
         dest / "cnefe" / f"cnefe_{scope}.csv.gz", Manifest(dest / "_manifest" / "cnefe.json"),
         workdir, smoke_bytes, match=("COD_MUNICIPIO", ibge) if ibge else None,
         keep_cols=None if ibge else CNEFE_COLS, encoding="auto", has_header=True)


# Agregados do Censo 2022 por setor censitário. `chave` é o nome da coluna do setor em cada arquivo;
# `colunas` lista o que o pipeline usa (None = todas). Nenhuma variável de cor ou raça é ingerida.
CENSO_TEMAS: dict[str, dict[str, Any]] = {
    "basico": {"arquivo": r"Agregados_por_setores_basico_BR[^\"]*\.zip", "chave": "CD_SETOR", "colunas": None},
    # população por faixa etária
    "demografia": {"arquivo": r"Agregados_por_setores_demografia_BR[^\"]*\.zip", "chave": "CD_setor",
                   "colunas": ["CD_setor", "V01006"] + [f"V010{n}" for n in range(31, 42)]},
    # domicílios ocupados, com 1 e 2 moradores, e por tipo (casa, casa de vila ou condomínio, apartamento, cortiço)
    "domicilio1": {"arquivo": r"Agregados_por_setores_caracteristicas_domicilio1_BR[^\"]*\.zip", "chave": "setor",
                   "colunas": ["setor", "V00001", "V00017", "V00018", "V00047", "V00048", "V00049", "V00050"]},
}


def ingest_censo(dest: Path, ibge: str | None, workdir: Path, smoke_bytes: int | None, cod_uf: str | None = None,
                 temas: tuple[str, ...] = ("basico",)) -> None:
    """Agregados do Censo por setor. O recorte é pelo prefixo do código do setor (UF ou município)."""
    scope = ibge or f"UF{cod_uf}"
    prefix = ibge or cod_uf
    manifest = Manifest(dest / "_manifest" / "censo.json")
    for tema in temas:
        spec = CENSO_TEMAS[tema]
        print(f"\n▸ IBGE · Censo 2022, agregados por setor: {tema} · {scope}", flush=True)
        name = ibge_find(IBGE_CENSO_DIR, spec["arquivo"])
        url = IBGE_CENSO_DIR + name
        head = _retry(lambda url=url: _request(url, "HEAD"))
        size = int(head.headers["Content-Length"])

        def keep(row: list[str]) -> bool:      # a coluna do setor é sempre a primeira nesses arquivos
            return row[0].startswith(prefix or "")

        _run(name, f"censo_{tema}_{scope}", url, size,
             {"arquivo": name, "tamanho": size, "recorte": scope, "colunas": spec["colunas"]},
             dest / "censo" / tema / f"setores_{tema}_{scope}.csv.gz", manifest,
             workdir, smoke_bytes, keep=keep, keep_cols=spec["colunas"], encoding="auto", has_header=True)


# --------------------------------------------------------------------------- indicadores municipais
SIDRA = "https://servicodados.ibge.gov.br/api/v3/agregados"
# (tabela, período, variáveis, classificações): todas do IBGE, nível município.
SIDRA_QUERIES = {
    # Censo 2022: rendimento domiciliar per capita médio e mediano
    "renda": ("10295", "2022", "13431|13534", "2[6794]|86[95251]|58[95253]"),
    # Censo 2022: moradores por classe de rendimento domiciliar per capita (total e acima de 2 SM)
    "classes": ("10296", "2022", "13604", "2[6794]|86[95251]|386[9680,9685,9686,9687,9688,9689,9690]"),
    # Censo 2022: população residente
    "populacao": ("9514", "2022", "93", "2[6794]|287[100362]|286[113635]"),
    # PIB dos Municípios: produto interno bruto a preços correntes (mil reais)
    "pib": ("5938", "2023", "37", ""),
    # Cadastro Central de Empresas: pessoal ocupado e salário médio mensal em reais
    "cempre": ("1685", "2021", "707|10143", ""),
}


def _sidra(table: str, period: str, variables: str, classif: str, cod_uf: str) -> dict:
    """{(variável, categoria da última classificação): {cod_municipio: (nome, valor)}}"""
    url = f"{SIDRA}/{table}/periodos/{period}/variaveis/{variables}?localidades=N6[N3[{cod_uf}]]"
    if classif:
        url += f"&classificacao={classif}"
    data = json.loads(_retry(lambda: _request(url, timeout=180).read().decode("utf-8")))
    out: dict = {}
    for var in data:
        for res in var["resultados"]:
            cat = next(iter(res["classificacoes"][-1]["categoria"])) if res["classificacoes"] else ""
            series = out.setdefault((var["id"], cat), {})
            for item in res["series"]:
                raw = next(iter(item["serie"].values()))
                try:
                    value = float(raw)
                except ValueError:          # "...", "-", "X": dado ausente ou sigiloso
                    value = None
                series[item["localidade"]["id"]] = (item["localidade"]["nome"], value)
    return out


def ingest_municipios(dest: Path, cod_uf: str) -> None:
    """Indicadores do IBGE por município: renda, público de maior renda, PIB per capita, salário formal."""
    print(f"\n▸ IBGE · indicadores municipais (SIDRA) · UF {cod_uf}", flush=True)
    q = {name: _sidra(*spec, cod_uf) for name, spec in SIDRA_QUERIES.items()}
    val = lambda name, key, cod: (q[name].get(key, {}).get(cod) or (None, None))[1]   # noqa: E731
    pop = q["populacao"][("93", "113635")]
    rows = []
    for cod, (nome, populacao) in sorted(pop.items()):
        total = val("classes", ("13604", "9680"), cod)
        acima = [val("classes", ("13604", c), cod) for c in ("9685", "9686", "9687", "9688", "9689", "9690")]
        pib = val("pib", ("37", ""), cod)
        rows.append({
            "cod_municipio": cod,
            "nome": re.sub(r"\s*(-\s*\w\w|\(\w\w\))$", "", nome),
            "populacao_2022": populacao,
            "renda_media_pc": val("renda", ("13431", "95253"), cod),
            "renda_mediana_pc": val("renda", ("13534", "95253"), cod),
            # parcela dos moradores com renda domiciliar per capita acima de 2 salários mínimos
            "publico_alvo_pct": (round(100 * sum(a or 0 for a in acima) / total, 2) if total else None),
            "pib_pc": round(pib * 1000 / populacao, 2) if pib and populacao else None,
            "pessoal_ocupado": val("cempre", ("707", ""), cod),
            "salario_medio": val("cempre", ("10143", ""), cod),
        })
    out = dest / "contexto_municipio" / f"municipios_UF{cod_uf}.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8", newline="") as gz:
        writer = csv.DictWriter(gz, fieldnames=list(rows[0]), delimiter=";", quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writeheader()
        writer.writerows([{k: ("" if v is None else v) for k, v in r.items()} for r in rows])
    missing = {k: sum(r[k] is None for r in rows) for k in rows[0] if k not in ("cod_municipio", "nome")}
    (dest / "_manifest").mkdir(parents=True, exist_ok=True)
    (dest / "_manifest" / "municipios.json").write_text(json.dumps({
        "tabelas": {name: {"tabela": spec[0], "periodo": spec[1]} for name, spec in SIDRA_QUERIES.items()},
        "municipios": len(rows), "ausentes_por_coluna": missing,
        "ingerido_em": datetime.now(UTC).isoformat(timespec="seconds")}, indent=2))
    ausentes = {k: v for k, v in missing.items() if v} or "nenhum"
    print(f"    {len(rows)} municípios -> {out.name} | valores ausentes: {ausentes}", flush=True)


# --------------------------------------------------------------------------- envio ao Volume
def upload_tree(local: Path, volume_path: str) -> None:
    """Envia a pasta local para um Volume do Unity Catalog (para rodar a ingestão fora do workspace)."""
    from databricks.sdk import WorkspaceClient  # pip install databricks-sdk

    client = WorkspaceClient()
    files = sorted(p for p in local.rglob("*") if p.is_file() and not p.name.endswith(".parcial"))
    print(f"\n▸ Enviando {len(files)} arquivos para {volume_path}", flush=True)
    for p in files:
        target = f"{volume_path.rstrip('/')}/{p.relative_to(local).as_posix()}"
        with open(p, "rb") as fh:
            client.files.upload(target, fh, overwrite=True)
        print(f"  {target}", flush=True)


def _parse_parts(text: str) -> set[int]:
    parts: set[int] = set()
    for chunk in filter(None, text.split(",")):
        lo, _, hi = chunk.partition("-")
        parts.update(range(int(lo), int(hi or lo) + 1))
    return parts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", required=True, help="pasta de landing (local ou /Volumes/...)")
    ap.add_argument("--ref", default="latest", help="mês de referência da Receita, AAAA-MM (padrão: o mais recente)")
    ap.add_argument("--sources", default="cnpj,cnefe,censo",
                    help="fontes a ingerir, separadas por vírgula: cnpj, cnefe, censo, municipios")
    ap.add_argument("--parts", default="", help="partes dos estabelecimentos, ex.: 0-9 ou 1,3 (padrão: todas)")
    ap.add_argument("--municipio-tom", default="7107", help="código do município na Receita (7107 = São Paulo)")
    ap.add_argument("--municipio-ibge", default="3550308", help="código IBGE do município")
    ap.add_argument("--uf-cnefe", default="35_SP", help="arquivo de UF do CNEFE")
    ap.add_argument("--uf", default=None, help="recorte estadual: sigla da UF (ex.: SP). Exige --cnaes")
    ap.add_argument("--cnaes", default="", help="no recorte estadual: CNAEs principais a manter, separados por vírgula")
    ap.add_argument("--workers", type=int, default=1, help="downloads da Receita em paralelo")
    ap.add_argument("--censo-temas", default="basico",
                    help="temas do Censo por setor, separados por vírgula: basico, demografia, domicilio1")
    ap.add_argument("--smoke-mb", type=int, default=0, help="teste rápido: lê só os primeiros N MB de cada arquivo")
    ap.add_argument("--keep-contact", action="store_true", help="mantém telefones e e-mails (padrão: em branco)")
    ap.add_argument("--workdir", default=None, help="pasta temporária para os ZIPs (padrão: temp do sistema)")
    ap.add_argument("--upload-volume", default=None, help="envia o resultado para este Volume via databricks-sdk")
    args = ap.parse_args(argv)

    dest = Path(args.dest)
    sources = {s.strip() for s in args.sources.split(",")}
    smoke = args.smoke_mb * 1_000_000 or None
    if smoke:
        print("MODO DE TESTE: apenas uma amostra de cada arquivo. Não use esta pasta como landing definitivo.")
    with tempfile.TemporaryDirectory(dir=args.workdir, prefix="geoscore_ingest_") as tmp:
        workdir = Path(tmp)
        cnaes = {c.strip() for c in args.cnaes.split(",") if c.strip()}
        if args.uf and not cnaes:
            raise SystemExit("--uf exige --cnaes: o estado inteiro sem filtro não cabe no landing.")
        if "cnpj" in sources:
            ingest_cnpj(dest, args.ref, args.municipio_tom, _parse_parts(args.parts), args.keep_contact, workdir, smoke,
                        uf=args.uf, cnaes=cnaes, workers=args.workers)
        if "cnefe" in sources:
            ingest_cnefe(dest, args.uf_cnefe, None if args.uf else args.municipio_ibge, workdir, smoke)
        if "censo" in sources:
            ingest_censo(dest, None if args.uf else args.municipio_ibge, workdir, smoke, cod_uf=args.uf_cnefe[:2],
                         temas=tuple(t.strip() for t in args.censo_temas.split(",") if t.strip()))
        if "municipios" in sources:
            ingest_municipios(dest, args.uf_cnefe[:2])
    if args.upload_volume:
        upload_tree(dest, args.upload_volume)
    print("\nIngestão concluída.", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
