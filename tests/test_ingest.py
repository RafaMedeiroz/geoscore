"""Ingestão: filtro em stream, higiene do CSV e idempotência. Sem rede: os ZIPs são montados aqui."""
import csv
import gzip
import io
import zipfile

import pytest

from geoscore import ingest


def _estab_row(municipio, **over):
    row = [""] * ingest.ESTAB_N_COLS
    row[0], row[1], row[2] = "12345678", "0001", "90"
    row[5], row[6], row[10], row[11] = "02", "20200115", "20200115", "4771701"
    row[14], row[15], row[18], row[19] = "RUA TESTE", "100", "01310100", "SP"
    row[ingest.ESTAB_COL_MUNICIPIO] = municipio
    row[22], row[27] = "999999999", "contato@exemplo.test"
    for k, v in over.items():
        row[int(k[1:])] = v
    return row


def _zip_of(rows, tmp_path, encoding="latin-1", header=None):
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";", quoting=csv.QUOTE_ALL, lineterminator="\r\n")
    if header:
        w.writerow(header)
    w.writerows(rows)
    path = tmp_path / "origem.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("K3241.K03200Y0.D61212.ESTABELE", buf.getvalue().encode(encoding))
    return path


def _read(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        return list(csv.reader(fh, delimiter=";"))


def test_filtra_municipio_e_apaga_contato(tmp_path):
    rows = [_estab_row("7107"), _estab_row("6001"), _estab_row("7107", c4="AÇAÍ & CIA")]
    out = tmp_path / "out.csv.gz"
    stats = ingest.filter_csv(ingest.zip_member_stream(_zip_of(rows, tmp_path)), out,
                              (ingest.ESTAB_COL_MUNICIPIO, "7107"), encoding="latin-1", has_header=False,
                              n_cols=ingest.ESTAB_N_COLS, blank_cols=ingest.ESTAB_COLS_CONTATO)
    got = _read(out)
    assert stats == {"lidas": 3, "mantidas": 2, "malformadas": 0}
    assert all(len(r) == ingest.ESTAB_N_COLS for r in got)
    assert all(r[i] == "" for r in got for i in ingest.ESTAB_COLS_CONTATO)
    assert got[1][4] == "AÇAÍ & CIA"                       # Latin-1 na origem, UTF-8 na saída
    assert got[0][18] == "01310100"                        # zeros à esquerda preservados


def test_campo_com_ponto_e_virgula_e_quebra_de_linha(tmp_path):
    rows = [_estab_row("7107", c16='SALA 2; FUNDOS "B"\nBLOCO C')]
    out = tmp_path / "out.csv.gz"
    ingest.filter_csv(ingest.zip_member_stream(_zip_of(rows, tmp_path)), out, (ingest.ESTAB_COL_MUNICIPIO, "7107"),
                      encoding="latin-1", has_header=False, n_cols=ingest.ESTAB_N_COLS)
    with gzip.open(out, "rt", encoding="utf-8") as fh:
        physical_lines = fh.read().splitlines()
    assert len(physical_lines) == 1                        # uma linha física por registro: sem multiLine no Spark
    assert _read(out)[0][16] == 'SALA 2; FUNDOS "B" BLOCO C'


def test_linha_com_colunas_a_mais_e_descartada_e_contada(tmp_path):
    rows = [_estab_row("7107"), _estab_row("7107") + ["sobrando"]]
    stats = ingest.filter_csv(ingest.zip_member_stream(_zip_of(rows, tmp_path)), tmp_path / "o.csv.gz",
                              (ingest.ESTAB_COL_MUNICIPIO, "7107"), encoding="latin-1", has_header=False,
                              n_cols=ingest.ESTAB_N_COLS)
    assert stats == {"lidas": 2, "mantidas": 1, "malformadas": 1}


def test_filtro_por_nome_de_coluna_e_layout_alterado(tmp_path):
    header = ["COD_UNICO_ENDERECO", "COD_UF", "COD_MUNICIPIO", "CEP"]
    rows = [["1", "35", "3550308", "01310100"], ["2", "35", "3509502", "13010000"]]
    path = _zip_of(rows, tmp_path, encoding="utf-8", header=header)
    out = tmp_path / "cnefe.csv.gz"
    stats = ingest.filter_csv(ingest.zip_member_stream(path), out, ("COD_MUNICIPIO", "3550308"),
                              encoding="auto", has_header=True)
    assert stats["mantidas"] == 1 and _read(out) == [header, rows[0]]
    with pytest.raises(SystemExit, match="não existe"):
        ingest.filter_csv(ingest.zip_member_stream(path), out, ("CD_MUNICIPIO_NOVO", "3550308"),
                          encoding="auto", has_header=True)


def test_saida_parcial_nunca_fica_com_o_nome_final(tmp_path):
    def broken():
        yield b'"a";"7107"\n'
        raise ConnectionError("queda no meio do arquivo")

    out = tmp_path / "out.csv.gz"
    with pytest.raises(ConnectionError):
        ingest.filter_csv(broken(), out, (1, "7107"), encoding="latin-1", has_header=False, n_cols=2)
    assert not out.exists()


def test_manifesto_torna_a_execucao_idempotente(tmp_path):
    out = tmp_path / "saida.csv.gz"
    out.write_bytes(b"x")
    m = ingest.Manifest(tmp_path / "_manifest" / "cnpj.json")
    sig = {"tamanho": 10, "modificado": "ontem"}
    assert not m.done("Estabelecimentos0.zip", sig, out)
    m.record("Estabelecimentos0.zip", sig, out, {"lidas": 1, "mantidas": 1, "malformadas": 0})
    again = ingest.Manifest(tmp_path / "_manifest" / "cnpj.json")
    assert again.done("Estabelecimentos0.zip", sig, out)
    assert not again.done("Estabelecimentos0.zip", {**sig, "tamanho": 11}, out)     # a origem mudou: reprocessa
    out.unlink()
    assert not again.done("Estabelecimentos0.zip", sig, out)                         # a saída sumiu: reprocessa


def test_propfind_e_partes():
    xml = """<?xml version="1.0"?><d:multistatus xmlns:d="DAV:">
      <d:response><d:href>/public.php/dav/files/T/2026-12/</d:href><d:propstat><d:prop/></d:propstat></d:response>
      <d:response><d:href>/public.php/dav/files/T/2026-12/Estabelecimentos0.zip</d:href><d:propstat><d:prop>
        <d:getcontentlength>2354000000</d:getcontentlength><d:getlastmodified>Sun, 13 Dec 2026 18:28:42 GMT</d:getlastmodified>
      </d:prop></d:propstat></d:response>
      <d:response><d:href>/public.php/dav/files/T/2026-12/sub/</d:href><d:propstat><d:prop/></d:propstat></d:response>
    </d:multistatus>"""
    entries = ingest.parse_propfind(xml)
    assert entries[0] == {"name": "Estabelecimentos0.zip", "is_dir": False, "size": 2354000000,
                          "modified": "Sun, 13 Dec 2026 18:28:42 GMT"}
    assert entries[1]["is_dir"] and entries[1]["name"] == "sub"
    assert ingest._parse_parts("0-2,7") == {0, 1, 2, 7} and ingest._parse_parts("") == set()
