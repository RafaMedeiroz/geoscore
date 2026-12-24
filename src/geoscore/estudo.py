"""Estudo de validação: o quanto dá para confiar no número da validação espacial.

    python -m geoscore.estudo --source real            # lê os extratos de data/ml_real
    python -m geoscore.estudo --source real --sem-gnn  # só o gradient boosting (minutos a menos)

Roda sobre os extratos que `geoscore.pipeline` deixa em `data/ml_<fonte>/` (não sobe o Spark) e
grava `validacao.json` na mesma pasta. São seis perguntas:

  1. ESPAÇO       o modelo em uso, a rede de grafos e a taxa do setor, em blocos espaciais.
  2. REFERÊNCIAS  o que cada variável explica sozinha, e o que o mês de abertura explica.
  3. TEMPO        treinar só com o passado e prever as aberturas do ano seguinte.
  4. INCERTEZA    bootstrap por blocos das diferenças entre modelos.
  5. RÓTULO       o resultado muda se INAPTA deixar de contar como encerramento?
  6. CANDIDATAS   comércio do entorno, histórico local e controle de época melhoram o modelo?

A pergunta 6 usa a mesma regra que decide a troca de modelo (`scoring.CHALLENGER_MARGIN`,
fixada antes de olhar o resultado): o AUC espacial precisa subir mais do que a margem.

Há um segundo critério, e ele NÃO foi fixado antes. As perguntas 2 e 3 mostraram que boa parte
do AUC espacial vem da época da abertura, não do local: o mês de abertura sozinho quase empata
com o modelo. Subir o AUC espacial pode ser só aprender melhor o calendário. Por isso um grupo
candidato também precisa melhorar, pela mesma margem, as duas leituras que não se beneficiam
da época: o AUC dentro de setor e ano e o AUC da validação temporal. Só é recomendado o grupo
que passa nos dois critérios.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, features, pipeline, relatorio, scoring
from .models import evaluate

TEST_YEARS = tuple(range(2017, 2025))       # coortes de teste da validação temporal
SITUACAO_INAPTA, SITUACAO_BAIXADA = 4, 8
# Como tratar INAPTA (omissa de declarações, sem baixa formal) no rótulo e na contagem de ativos.
CENARIOS_INAPTA = {
    "inapta_encerra": "INAPTA conta como encerramento na data da inaptidão (regra em uso)",
    "inapta_ativa": "INAPTA segue contando como ativa; só BAIXADA encerra",
    "sem_inaptas": "estabelecimentos INAPTOS saem do estudo; só BAIXADA encerra",
}


def _step(msg: str) -> float:
    print(f"\n━━ {msg}", flush=True)
    return time.time()


def _clean(obj):
    """Deixa o resultado serializável: tira vetores de previsão e converte tipos do NumPy."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items() if k not in ("oof", "folds", "pred", "avaliadas", "_res")}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def arms(store: features.FeatureStore) -> dict[str, list[str]]:
    """Conjuntos de features comparados: a base e a base somada a cada grupo candidato com fonte."""
    base = [c for c in store.candidates if c in features.BASE_FEATURES]
    out = {"base": base}
    for name, cols in features.CANDIDATE_GROUPS.items():
        have = [c for c in cols if c in store.candidates]
        if have:
            out[name] = base + have
    do_local = features.ENTORNO_FEATURES + features.HISTORICO_FEATURES
    if "entorno" in out and "historico" in out:          # tudo que descreve o lugar, sem o calendário
        out["local"] = base + [c for c in store.candidates if c in do_local]
    if len(out) > 2:
        out["todas"] = list(store.candidates)
    return out


def scenario_est(est: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """Estabelecimentos com a coluna `encerrada` segundo o cenário de tratamento de INAPTA."""
    codigo = est["situacao_codigo"]
    if scenario == "inapta_encerra":
        return est.assign(encerrada=codigo.isin([SITUACAO_INAPTA, SITUACAO_BAIXADA]))
    if scenario == "inapta_ativa":
        return est.assign(encerrada=codigo == SITUACAO_BAIXADA)
    if scenario == "sem_inaptas":
        return est[codigo != SITUACAO_INAPTA].assign(encerrada=lambda d: d["situacao_codigo"] == SITUACAO_BAIXADA)
    raise ValueError(f"Cenário desconhecido: {scenario}")


def scenario_training_set(inputs: pipeline.ModelInputs, scenario: str, as_of: str) -> tuple[pd.DataFrame, pd.Series]:
    """Treino refeito do zero para um cenário, pela implementação de referência em NumPy.

    Painel e rótulo mudam juntos: quem deixa de contar como encerrado continua nos concorrentes.
    É o mesmo caminho que o teste de paridade compara com a gold em SQL.
    """
    assert inputs.est is not None
    # Como na gold: só hexágonos da grade que têm contexto no lakehouse (algum endereço do CNEFE).
    cells = set(inputs.ctx.loc[inputs.ctx["populacao"].notna(), "h3"])
    est = scenario_est(inputs.est, scenario)
    est = est[est["h3"].isin(cells)].reset_index(drop=True)
    n_months = config.month_to_index(as_of[:7])
    panel = features.build_panel(est, inputs.ctx, n_months, inputs.perfil)
    train = features.build_training_set(est, features.FeatureStore(panel), as_of)
    return train, train["hex_idx"].map(inputs.ctx["bloco"])


def label_sensitivity(inputs: pipeline.ModelInputs, as_of: str) -> dict:
    """Validação espacial do gradient boosting em cada cenário de tratamento de INAPTA."""
    est = inputs.est
    assert est is not None
    lifetime = (est["data_situacao_cadastral"] - est["data_inicio_atividade"]).dt.days
    cedo = lifetime < config.HORIZON_DAYS
    out: dict = {
        "situacao_atual": {str(k): int(v) for k, v in est["situacao_cadastral"].value_counts().items()},
        "encerramentos_antes_de_24m": {
            "baixada": int(((est["situacao_codigo"] == SITUACAO_BAIXADA) & cedo).sum()),
            "inapta": int(((est["situacao_codigo"] == SITUACAO_INAPTA) & cedo).sum()),
        },
        "cenarios": {},
    }
    for scenario, descricao in CENARIOS_INAPTA.items():
        train, blocks = scenario_training_set(inputs, scenario, as_of)
        res = evaluate.cross_validate(train, blocks, verbose=False)
        row = {"descricao": descricao, "n_treino": len(train),
               "taxa_sobrevivencia": float(train[evaluate.LABEL].mean()),
               "gbdt": _clean(res["gbdt"]), "setor": _clean(res["setor"])}
        if scenario == "inapta_encerra":
            row["paridade_com_a_gold"] = parity(train, inputs.train)
        out["cenarios"][scenario] = row
        print(f"  {scenario}: {len(train):,} linhas, {row['taxa_sobrevivencia']:.1%} sobrevivem | "
              f"GBDT AUC {res['gbdt']['auc']:.4f} (dentro de setor e ano {res['gbdt']['auc_setor_ano']:.4f}) | "
              f"setor {res['setor']['auc']:.4f}", flush=True)
    return out


def parity(reference: pd.DataFrame, product: pd.DataFrame) -> dict:
    """Confere que o treino da referência em NumPy é o mesmo que saiu da gold: linhas, rótulo e features."""
    a = reference.set_index("cnpj").sort_index()
    b = product.set_index("cnpj").sort_index()
    comuns = a.index.intersection(b.index)
    out: dict = {"linhas_referencia": len(a), "linhas_gold": len(b), "linhas_em_comum": len(comuns),
                 "mesmas_linhas": bool(a.index.equals(b.index))}
    if len(comuns):
        check = [c for c in features.BASE_FEATURES if c in a.columns and c in b.columns]
        check += ["mes_estado", evaluate.LABEL]
        diff = np.abs(a.loc[comuns, check].to_numpy(float) - b.loc[comuns, check].to_numpy(float))
        escala = np.maximum(np.abs(b.loc[comuns, check].to_numpy(float)), 1.0)
        out["maior_diferenca_relativa"] = float((diff / escala).max())
    return out


def app_summary(result: dict) -> dict:
    """O pouco do estudo que a folha de metodologia do app mostra."""
    esp, tmp = result["espacial"], result["temporal"]
    return {
        "auc_espacial": esp["gbdt"]["auc"], "auc_espacial_dp": esp["gbdt"]["auc_dp"],
        "auc_dentro_de_setor_e_ano": esp["gbdt"]["auc_setor_ano"],
        "pr_auc_fechamento": esp["gbdt"]["pr_auc_fechamento"],
        "taxa_fechamento": 1 - result["taxa_sobrevivencia"],
        "ece": esp["gbdt"]["ece"],
        "auc_temporal": tmp["gbdt"]["auc"], "auc_temporal_dp": tmp["gbdt"]["auc_dp"],
        "auc_temporal_setor": tmp["setor"]["auc"],
        "anos_de_teste": [int(a) for a in tmp["anos"]],
        "auc_espaco_tempo": result["espaco_tempo"]["gbdt"]["auc"],
    }


def run(source: str = "real", with_gnn: bool = True, bootstrap: int = 500, save_to: Path | None = None,
        report_to: Path | None = None) -> dict:
    """Roda o estudo sobre os extratos de `source` e grava `validacao.json`.

    `save_to` recebe uma cópia do JSON e `report_to`, o relatório em Markdown.
    """
    t_start = time.time()
    P = pipeline.paths(source if config.PROFILE.key == "demo" else "real")
    report = json.loads((P["lake"] / "_relatorio.json").read_text())
    as_of = report["data_de_corte"]

    t0 = _step("Entradas: painel, features adotadas e candidatas")
    inputs = pipeline.load_inputs(P, candidates=True)
    train, y, store = inputs.train, inputs.y, inputs.store
    grupos = arms(store)
    node_x, adj = pipeline.graph_inputs(inputs, with_gnn and config.PROFILE.use_gnn)
    folds = evaluate.spatial_folds(inputs.blocks)
    print(f"   {len(train):,} linhas de treino; conjuntos de features: "
          + ", ".join(f"{k} ({len(v) - 1})" for k, v in grupos.items()) + f"  [{time.time() - t0:.0f}s]")

    result: dict = {"fonte": source, "data_de_corte": as_of, "n_treino": len(train),
                    "taxa_sobrevivencia": float(y.mean()), "margem_de_troca": scoring.CHALLENGER_MARGIN,
                    "features": {k: len(v) - 1 for k, v in grupos.items()}}

    # ---- 1. espaço -----------------------------------------------------------------------
    _step("1. Validação espacial (5 folds de blocos H3)")
    truth_path = P["ml"] / "verdade.parquet"
    truth = pd.read_parquet(truth_path) if truth_path.exists() and source == "sintetico" else None
    cv = pipeline.spatial_cv(inputs, node_x, adj, truth)
    esp = cv.pop("_res")
    if node_x is not None or not config.PROFILE.use_gnn:
        # Mesma validação que o pipeline faria: ele pode reaproveitar com --skip-cv. Com --sem-gnn
        # o arquivo não é tocado, para a comparação com a rede de grafos não se perder.
        (P["ml"] / "metricas.json").write_text(json.dumps(cv, indent=2))
    pipeline.print_cv(cv)
    result["espacial"] = {k: cv[k] for k in ("gbdt", "gnn", "setor") if k in cv}
    result["espacial"]["gbdt_cv_aleatoria_auc"] = cv["gbdt_cv_aleatoria_auc"]
    result["por_setor"] = cv["por_setor"]
    result["calibracao_gbdt"] = evaluate.calibration_table(y, esp["oof"]["gbdt"])

    # ---- 2. referências ------------------------------------------------------------------
    _step("2. Referências de uma variável só")
    singles = [c for c in store.features if c != "setor_idx"] + ["mes_estado"]
    uma = evaluate.single_feature_baselines(train, folds, singles)
    # A referência mais dura: setor e mês de abertura, sem nenhuma informação do endereço.
    com_setor = evaluate.single_feature_baselines(train, folds, ["mes_estado"], with_sector=True)
    ordem = sorted(uma, key=lambda c: -uma[c]["auc"])
    result["uma_variavel"] = {c: uma[c] for c in ordem}
    result["setor_mais_uma_variavel"] = com_setor
    for c in ordem[:5]:
        print(f"   só {c}: AUC {uma[c]['auc']:.4f}")
    for c, m in com_setor.items():
        print(f"   setor + {c}: AUC {m['auc']:.4f} (dentro de setor e ano {m['auc_setor_ano']:.4f})")

    # ---- 3. tempo ------------------------------------------------------------------------
    _step("3. Validação temporal (treina com o passado, prevê o ano)")
    tmp = evaluate.temporal_validate(train, TEST_YEARS, node_x, adj, features=store.features)
    result["temporal"] = _clean(tmp)
    print("   lugar novo e ano futuro ao mesmo tempo:")
    et = evaluate.temporal_validate(train, TEST_YEARS, features=store.features, spatial=folds)
    result["espaco_tempo"] = _clean(et)
    for nome, r in (("temporal", tmp), ("espaço-tempo", et)):
        print(f"   {nome}: GBDT {r['gbdt']['auc']:.4f} ± {r['gbdt']['auc_dp']:.4f} | setor {r['setor']['auc']:.4f}"
              + (f" | GNN {r['gnn']['auc']:.4f}" if "gnn" in r else ""))

    # ---- 4. incerteza --------------------------------------------------------------------
    _step(f"4. Bootstrap por blocos ({bootstrap} reamostragens)")
    blocks = inputs.blocks.to_numpy()
    oof = esp["oof"]
    boot = {"gbdt_menos_setor": evaluate.bootstrap_diff(y, oof["gbdt"], oof["setor"], folds, blocks, bootstrap)}
    if "gnn" in oof:
        boot["gnn_menos_gbdt"] = evaluate.bootstrap_diff(y, oof["gnn"], oof["gbdt"], folds, blocks, bootstrap)
    done, year = tmp["avaliadas"], evaluate.cohort_year(train["mes_estado"].to_numpy())
    meses = train["mes_estado"].to_numpy()
    boot["temporal_gbdt_menos_setor"] = evaluate.bootstrap_diff(
        y[done], tmp["pred"]["gbdt"][done], tmp["pred"]["setor"][done], year[done], meses[done], bootstrap)
    result["bootstrap"] = boot
    for k, v in boot.items():
        print(f"   {k}: {v['diferenca']:+.4f}  IC95 [{v['ic95'][0]:+.4f}, {v['ic95'][1]:+.4f}]")

    # ---- 5. rótulo -----------------------------------------------------------------------
    if inputs.est is not None:
        _step("5. Sensibilidade do rótulo: como tratar INAPTA")
        result["sensibilidade_inapta"] = label_sensitivity(inputs, as_of)

    # ---- 6. features candidatas ----------------------------------------------------------
    _step("6. Features candidatas contra a base")
    base_esp, base_tmp = esp, tmp
    if store.features != grupos["base"]:        # há grupo adotado: a base é reavaliada à parte
        base_esp = evaluate.cross_validate(train, inputs.blocks, verbose=False, features=grupos["base"])
        base_tmp = evaluate.temporal_validate(train, TEST_YEARS, features=grupos["base"], verbose=False)
        print(f"   base: espacial {base_esp['gbdt']['auc']:.4f} | temporal {base_tmp['gbdt']['auc']:.4f}")
    result["base"] = {"espacial": _clean(base_esp["gbdt"]), "temporal": _clean(base_tmp["gbdt"])}
    candidatas: dict = {}
    for nome, cols in grupos.items():
        if nome == "base":
            continue
        r = evaluate.cross_validate(train, inputs.blocks, verbose=False, features=cols)
        t = evaluate.temporal_validate(train, TEST_YEARS, features=cols, verbose=False)
        margem = scoring.CHALLENGER_MARGIN
        ganho = r["gbdt"]["auc"] - base_esp["gbdt"]["auc"]
        ganho_tmp = t["gbdt"]["auc"] - base_tmp["gbdt"]["auc"]
        ganho_sa = r["gbdt"]["auc_setor_ano"] - base_esp["gbdt"]["auc_setor_ano"]
        cand = candidatas[nome] = {
            "features": len(cols) - 1,
            "espacial": _clean(r["gbdt"]),
            "temporal": _clean(t["gbdt"]),
            "ganho_auc_espacial": ganho,
            "ganho_auc_temporal": ganho_tmp,
            "ganho_auc_setor_ano": ganho_sa,
            "bootstrap_espacial": evaluate.bootstrap_diff(y, r["oof"]["gbdt"], base_esp["oof"]["gbdt"], folds,
                                                          blocks, bootstrap),
            "passa_da_margem": bool(ganho > margem),                            # regra fixada antes
            "passa_sem_a_epoca": bool(ganho_sa > margem and ganho_tmp > margem),    # critério acrescentado depois
        }
        cand["recomendado"] = cand["passa_da_margem"] and cand["passa_sem_a_epoca"]
        print(f"   {nome} (+{len(cols) - len(grupos['base'])} features): espacial {r['gbdt']['auc']:.4f} "
              f"({ganho:+.4f}, IC95 [{cand['bootstrap_espacial']['ic95'][0]:+.4f}, "
              f"{cand['bootstrap_espacial']['ic95'][1]:+.4f}]) | dentro de setor e ano {ganho_sa:+.4f} | "
              f"temporal {t['gbdt']['auc']:.4f} ({ganho_tmp:+.4f}) | "
              f"{'RECOMENDADO' if cand['recomendado'] else 'não recomendado'}")
    result["candidatas"] = candidatas
    result["grupos_adotados"] = list(features.ADOPTED_GROUPS)
    result["grupos_recomendados"] = [k for k, v in candidatas.items()
                                     if v["recomendado"] and k in features.CANDIDATE_GROUPS]

    result["resumo_app"] = app_summary(result)
    result["segundos"] = round(time.time() - t_start, 1)
    result["executado_em"] = datetime.now(UTC).isoformat(timespec="seconds")
    result = _clean(result)
    for path in filter(None, (P["ml"] / "validacao.json", save_to)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"\nResultado gravado em {path}")
    if report_to is not None:
        report_to.parent.mkdir(parents=True, exist_ok=True)
        report_to.write_text(relatorio.render(result))
        print(f"Relatório gravado em {report_to}")
    print(f"Estudo concluído em {result['segundos'] / 60:.1f} min")
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["sintetico", "real"], default="real")
    ap.add_argument("--sem-gnn", action="store_true", help="não treina a rede de grafos (bem mais rápido)")
    ap.add_argument("--bootstrap", type=int, default=500, help="reamostragens do bootstrap por blocos")
    ap.add_argument("--registrar", default=None, help="grava também uma cópia do resultado neste arquivo")
    ap.add_argument("--relatorio", default=None, help="grava o relatório em Markdown neste arquivo")
    a = ap.parse_args(argv)
    run(a.source, not a.sem_gnn, a.bootstrap, Path(a.registrar) if a.registrar else None,
        Path(a.relatorio) if a.relatorio else None)


if __name__ == "__main__":
    main()
