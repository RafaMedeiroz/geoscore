"""Relatório do estudo de validação em Markdown, gerado do `validacao.json`.

    python -m geoscore.relatorio data/ml_real/validacao.json docs/validacao.md
    python -m geoscore.relatorio data/ml_real/validacao.json docs/validacao.md --readme README.md

Com `--readme`, as tabelas do README que ficam entre os marcadores `<!-- validacao:NOME -->` e
`<!-- /validacao:NOME -->` são reescritas a partir do mesmo JSON: nenhum número de tabela é
copiado à mão.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from . import config

MODELOS = {"setor": "Taxa do setor (ignora o local)", "gbdt": "Gradient boosting", "gnn": "Rede de grafos (GraphSAGE)"}
CENARIOS = {"inapta_encerra": "INAPTA encerra (regra em uso)", "inapta_ativa": "INAPTA segue ativa",
            "sem_inaptas": "Sem os INAPTOS"}
CANDIDATAS = {"entorno": "Comércio do entorno", "historico": "Histórico local de encerramentos",
              "epoca": "Controle de época", "local": "Entorno + histórico", "todas": "Todas as candidatas"}
BOOTSTRAP = {"gbdt_menos_setor": "Gradient boosting − taxa do setor (espacial)",
             "gnn_menos_gbdt": "Rede de grafos − gradient boosting (espacial)",
             "temporal_gbdt_menos_setor": "Gradient boosting − taxa do setor (temporal)",
             "temporal_gnn_menos_gbdt": "Rede de grafos − gradient boosting (temporal)"}


def n(v: float | None, nd: int = 3) -> str:
    """Número com vírgula decimal; travessão quando não há valor."""
    return "—" if v is None else f"{v:.{nd}f}".replace(".", ",")


def signed(v: float, nd: int = 4) -> str:
    return f"{v:+.{nd}f}".replace(".", ",")


def pct(v: float, nd: int = 1) -> str:
    return f"{100 * v:.{nd}f}%".replace(".", ",")


def thousands(v: int) -> str:
    return f"{v:,}".replace(",", ".")


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def _metric_row(name: str, m: dict) -> list[str]:
    faixa = f"{n(m['auc_min'])} a {n(m['auc_max'])}" if "auc_min" in m else "—"
    return [name, n(m["auc"]), n(m.get("auc_dp")), faixa, n(m.get("auc_setor_ano")), n(m.get("pr_auc_fechamento")),
            n(m.get("brier")), n(m.get("ece"))]


def spatial_table(r: dict) -> str:
    esp, uma = r["espacial"], r["uma_variavel"]
    melhor = next(c for c in uma if c != "mes_estado")           # já vêm ordenadas pelo AUC
    rows = [_metric_row(MODELOS["setor"], esp["setor"]),
            _metric_row("Só o mês de abertura", uma["mes_estado"]),
            _metric_row("Setor + mês de abertura", r["setor_mais_uma_variavel"]["mes_estado"]),
            _metric_row(f"Melhor variável do modelo sozinha (`{melhor}`)", uma[melhor]),
            _metric_row(MODELOS["gbdt"], esp["gbdt"])]
    if "gnn" in esp:
        rows.append(_metric_row(MODELOS["gnn"], esp["gnn"]))
    return table(["Modelo", "AUC", "± dp", "Faixa dos folds", "AUC dentro de setor e ano",
                  "Precisão média (encerramento)", "Brier", "ECE"], rows)


def designs_table(r: dict) -> str:
    def cell(block: dict, model: str) -> str:
        return f"{n(block[model]['auc'])} ± {n(block[model]['auc_dp'])}" if model in block else "—"

    anos = list(r["temporal"]["anos"])
    rows = [["Folds sorteados linha a linha (ingênua)", "—", n(r["espacial"]["gbdt_cv_aleatoria_auc"]), "—"]]
    for nome, block in ((f"Blocos espaciais ({len(r['espacial']['gbdt']['auc_por_fold'])} folds)", r["espacial"]),
                        (f"Temporal ({anos[0]} a {anos[-1]}, ano a ano)", r["temporal"]),
                        ("Lugar novo e ano futuro ao mesmo tempo", r["espaco_tempo"])):
        rows.append([nome, cell(block, "setor"), cell(block, "gbdt"), cell(block, "gnn")])
    return table(["Desenho da validação", "Taxa do setor", "Gradient boosting", "Rede de grafos"], rows)


def years_table(r: dict) -> str:
    tmp = r["temporal"]
    rows = []
    for ano, info in tmp["anos"].items():
        rows.append([ano, thousands(info["treino"]), thousands(info["teste"]), pct(info["taxa_sobrevivencia"]),
                     n(tmp["setor"]["auc_por_ano"][ano]), n(tmp["gbdt"]["auc_por_ano"][ano]),
                     n(tmp["gnn"]["auc_por_ano"][ano]) if "gnn" in tmp else "—"])
    return table(["Ano das aberturas", "Linhas de treino", "Linhas de teste", "Sobrevivem 24 meses", "Taxa do setor",
                  "Gradient boosting", "Rede de grafos"], rows)


def bootstrap_table(r: dict) -> str:
    rows = [[BOOTSTRAP.get(k, k), signed(v["diferenca"]), f"{signed(v['ic95'][0])} a {signed(v['ic95'][1])}"]
            for k, v in r["bootstrap"].items()]
    return table(["Diferença de AUC", "Estimativa", "Intervalo de 95%"], rows)


def singles_table(r: dict, top: int = 10) -> str:
    rows = [[f"`{c}`", n(m["auc"]), n(m["auc_setor_ano"]), n(m["pr_auc_fechamento"])]
            for c, m in list(r["uma_variavel"].items())[:top]]
    return table(["Variável sozinha", "AUC", "AUC dentro de setor e ano", "Precisão média (encerramento)"], rows)


def sensitivity_table(r: dict) -> str:
    rows = [[CENARIOS.get(k, k), thousands(c["n_treino"]), pct(c["taxa_sobrevivencia"]), n(c["setor"]["auc"]),
             f"{n(c['gbdt']['auc'])} ± {n(c['gbdt']['auc_dp'])}", n(c["gbdt"]["auc_setor_ano"]),
             n(c["gbdt"]["pr_auc_fechamento"])]
            for k, c in r["sensibilidade_inapta"]["cenarios"].items()]
    return table(["Tratamento de INAPTA", "Linhas", "Sobrevivem 24 meses", "AUC da taxa do setor",
                  "AUC do gradient boosting", "AUC dentro de setor e ano", "Precisão média (encerramento)"], rows)


def candidates_table(r: dict) -> str:
    rows = []
    for k, c in r["candidatas"].items():
        ic = c["bootstrap_espacial"]["ic95"]
        rows.append([CANDIDATAS.get(k, k), str(c["features"] - r["features"]["base"]),
                     f"{n(c['espacial']['auc'], 4)} ({signed(c['ganho_auc_espacial'])})",
                     f"{signed(ic[0])} a {signed(ic[1])}", signed(c["ganho_auc_setor_ano"]),
                     signed(c["ganho_auc_temporal"]), "sim" if c["recomendado"] else "não"])
    return table(["Acrescentado à base", "Features", "AUC espacial (ganho)", "IC 95% do ganho",
                  "Ganho dentro de setor e ano", "Ganho temporal", "Recomendado"], rows)


def calibration_table(r: dict) -> str:
    rows = [[str(i + 1), thousands(d["n"]), pct(d["previsto"]), pct(d["observado"]),
             signed(100 * (d["observado"] - d["previsto"]), 1)] for i, d in enumerate(r["calibracao_gbdt"])]
    return table(["Decil da previsão", "Linhas", "Sobrevivência prevista", "Observada", "Diferença (p.p.)"], rows)


def sectors_table(r: dict) -> str:
    labels = {s.key: s.label for s in config.SECTORS}
    rows = [[labels.get(k, k), thousands(v["n"]), pct(v["taxa_sobrevivencia"]), n(v["auc_gbdt"])]
            for k, v in sorted(r["por_setor"].items(), key=lambda kv: -(kv[1]["auc_gbdt"] or 0))]
    return table(["Setor", "Aberturas", "Sobrevivem 24 meses", "AUC"], rows)


def render(r: dict) -> str:
    """O relatório completo. Cada seção responde a uma das perguntas do estudo."""
    base = r["features"]["base"]
    parts = [
        "# Validação do modelo de sobrevivência",
        f"Gerado por `python -m geoscore.estudo` em {r['executado_em'][:10]}, sobre {thousands(r['n_treino'])} "
        f"aberturas com 24 meses de observação (data de corte {r['data_de_corte']}; "
        f"{pct(r['taxa_sobrevivencia'])} sobrevivem). O modelo em uso tem {base} features. "
        f"A margem para adotar um desafiante é {n(r['margem_de_troca'])} de AUC.",
        "## 1. Validação espacial e referências simples",
        "Cinco folds de blocos H3 inteiros. AUC e precisão média são a média dos folds; `± dp` é o desvio-padrão "
        "entre eles. O AUC dentro de setor e ano só compara negócios do mesmo setor abertos no mesmo ano, no "
        "mesmo fold: tira da conta o efeito do ano, mas não o do mês dentro do ano, e por isso a referência de "
        "setor + mês de abertura, que não sabe nada do endereço, fica acima de 0,5 nessa coluna. O sinal do "
        "local é o que o modelo faz além dela.",
        spatial_table(r),
        "## 2. O mesmo modelo em três desenhos de validação",
        "AUC médio ± desvio-padrão entre folds (ou entre anos).",
        designs_table(r),
        "### Validação temporal, ano a ano",
        "Cada ano é previsto por um modelo treinado só com aberturas cujo desfecho já era conhecido em 1º de "
        "janeiro daquele ano.",
        years_table(r),
        "## 3. Incerteza das diferenças",
        f"Bootstrap com {r['bootstrap_reamostragens']} reamostragens de blocos espaciais "
        "inteiros dentro de cada fold (na temporal, de meses de abertura dentro de cada ano).",
        bootstrap_table(r),
        *(["A validação espacial da rede de grafos foi reaproveitada do `metricas.json` gravado pelo pipeline "
           "(mesma amostra, mesmos folds, gradient boosting idêntico fold a fold). Sem as previsões dela, não há "
           "intervalo para a diferença entre a rede e o gradient boosting na validação espacial."]
          if r["espacial"].get("gnn_reaproveitada_do_pipeline") else []),
        "## 4. O que cada variável explica sozinha",
        singles_table(r),
    ]
    if "sensibilidade_inapta" in r:
        s = r["sensibilidade_inapta"]
        cedo = s["encerramentos_antes_de_24m"]
        total = sum(s["situacao_atual"].values())
        parts += [
            "## 5. Sensibilidade do rótulo: como tratar INAPTA",
            f"Dos {thousands(total)} estabelecimentos, {thousands(s['situacao_atual'].get('INAPTA', 0))} estão "
            f"INAPTOS. Entre os encerramentos em menos de 24 meses, {thousands(cedo['baixada'])} são baixas e "
            f"{thousands(cedo['inapta'])} são inaptidões. Painel e rótulo são refeitos em cada cenário.",
            sensitivity_table(r),
        ]
    parts += [
        "## 6. Features candidatas",
        "Cada grupo é somado à base e avaliado nos mesmos folds. Recomendado: ganho de AUC espacial acima da "
        "margem E ganho acima da margem nas duas leituras sem a época (dentro de setor e ano; temporal).",
        candidates_table(r),
        "## 7. Calibração do gradient boosting (validação espacial)",
        calibration_table(r),
        "## 8. Por setor",
        sectors_table(r),
    ]
    return "\n\n".join(parts) + "\n"


README_TABLES = {"espacial": spatial_table, "desenhos": designs_table, "anos": years_table,
                 "bootstrap": bootstrap_table, "sensibilidade": sensitivity_table, "candidatas": candidates_table,
                 "setores": sectors_table}


def update_readme(text: str, r: dict) -> str:
    """Reescreve os blocos marcados do README com as tabelas do estudo. Marcador desconhecido é erro."""
    def fill(match: re.Match) -> str:
        name = match.group(1)
        if name not in README_TABLES:
            raise KeyError(f"Marcador de tabela desconhecido no README: {name}")
        return f"<!-- validacao:{name} -->\n{README_TABLES[name](r)}\n<!-- /validacao:{name} -->"

    return re.sub(r"<!-- validacao:(\w+) -->.*?<!-- /validacao:\1 -->", fill, text, flags=re.DOTALL)


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    readme = None
    if "--readme" in args:
        i = args.index("--readme")
        readme, args = Path(args[i + 1]), args[:i] + args[i + 2:]
    if len(args) != 2:
        raise SystemExit(__doc__)
    result = json.loads(Path(args[0]).read_text())
    Path(args[1]).write_text(render(result))
    print(f"Relatório gravado em {args[1]}")
    if readme is not None:
        readme.write_text(update_readme(readme.read_text(), result))
        print(f"Tabelas atualizadas em {readme}")


if __name__ == "__main__":
    main()
