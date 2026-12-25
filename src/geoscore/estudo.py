"""Estudo de validação: o quanto dá para confiar no número da validação espacial.

    python -m geoscore.estudo --source real            # lê os extratos de data/ml_real
    python -m geoscore.estudo --source real --sem-gnn  # só o gradient boosting (bem mais rápido)
    python -m geoscore.estudo --source real --retomar --threads 2   # continua de onde parou

Roda sobre os extratos que `geoscore.pipeline` deixa em `data/ml_<fonte>/` (não sobe o Spark) e
grava `validacao.json` na mesma pasta. Cada etapa concluída vai para `validacao_parcial.json` e
as previsões fora da amostra para `validacao_previsoes.parquet`. São seis perguntas:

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
        drop = ("oof", "folds", "pred", "avaliadas", "_res")
        return {str(k): _clean(v) for k, v in obj.items() if k not in drop}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def arms(store: features.FeatureStore, combos: bool = True) -> dict[str, list[str]]:
    """Conjuntos de features comparados: a base e a base somada a cada grupo candidato com fonte.

    Com `combos`, entram também as combinações: "local" (entorno + histórico) e "todas".
    """
    base = [c for c in store.candidates if c in features.BASE_FEATURES]
    out = {"base": base}
    for name, cols in features.CANDIDATE_GROUPS.items():
        have = [c for c in cols if c in store.candidates]
        if have:
            out[name] = base + have
    if not combos:
        return out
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
    est = scenario_est(inputs.est, scenario)
    est = est[est["h3"].isin(set(inputs.panel.cells))].reset_index(drop=True)
    n_months = config.month_to_index(as_of[:7])
    # Como na gold: todo estabelecimento da grade conta como concorrente no painel, mas só vira
    # linha de treino quem está em hexágono com contexto no lakehouse (algum endereço do CNEFE).
    panel = features.build_panel(est, inputs.ctx, n_months, inputs.perfil)
    com_contexto = set(inputs.ctx.loc[inputs.ctx["populacao"].notna(), "h3"])
    rows = est[est["h3"].isin(com_contexto)].reset_index(drop=True)
    train = features.build_training_set(rows, features.FeatureStore(panel), as_of)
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


class Progress:
    """Resultado parcial do estudo, gravado ao fim de cada etapa.

    O estudo leva de dezenas de minutos a mais de uma hora em máquina ocupada. Com o parcial em
    disco, uma execução interrompida é retomada de onde parou (`--retomar`) em vez de recomeçar.
    As previsões fora da amostra ficam em Parquet, alinhadas às linhas de treino: são elas que
    as etapas seguintes (bootstrap, comparação com as candidatas) consomem.
    """

    def __init__(self, folder: Path, key: dict, n_rows: int, resume: bool = False):
        self.json_path = folder / "validacao_parcial.json"
        self.pred_path = folder / "validacao_previsoes.parquet"
        self.result: dict = {**key, "etapas": []}
        self.pred = pd.DataFrame(index=range(n_rows))
        if resume and self.json_path.exists() and self.pred_path.exists():
            saved = json.loads(self.json_path.read_text())
            if all(saved.get(k) == v for k, v in key.items()):
                self.result, self.pred = saved, pd.read_parquet(self.pred_path)
                print(f"   retomando: etapas já concluídas: {', '.join(saved['etapas']) or 'nenhuma'}")
            else:
                print("   o parcial em disco é de outros dados: começando do zero")

    def has(self, step: str) -> bool:
        return step in self.result["etapas"]

    def forget(self, step: str) -> None:
        """Desmarca uma etapa para que ela seja refeita nesta execução."""
        if step in self.result["etapas"]:
            self.result["etapas"].remove(step)

    def save(self, step: str | None = None) -> None:
        """Grava o parcial; com `step`, marca a etapa como concluída."""
        if step is not None and step not in self.result["etapas"]:
            self.result["etapas"].append(step)
        self.result = _clean(self.result)
        self.json_path.write_text(json.dumps(self.result, indent=2, ensure_ascii=False))
        self.pred.to_parquet(self.pred_path, index=False)

    def vector(self, name: str) -> np.ndarray:
        return self.pred[name].to_numpy()


def _candidate(name: str, cols: list[str], n_base: int, inputs: pipeline.ModelInputs, folds: np.ndarray,
               base: dict, bootstrap: int) -> dict:
    """Um conjunto candidato contra a base: validação espacial e temporal, ganhos e critérios."""
    train, y, margem = inputs.train, inputs.y, scoring.CHALLENGER_MARGIN
    r = evaluate.cross_validate(train, inputs.blocks, verbose=False, features=cols)
    t = evaluate.temporal_validate(train, TEST_YEARS, features=cols, verbose=False)
    ganho = r["gbdt"]["auc"] - base["espacial"]["auc"]
    ganho_tmp = t["gbdt"]["auc"] - base["temporal"]["auc"]
    ganho_sa = r["gbdt"]["auc_setor_ano"] - base["espacial"]["auc_setor_ano"]
    boot = evaluate.bootstrap_diff(y, r["oof"]["gbdt"], base["oof"], folds, inputs.blocks.to_numpy(), bootstrap)
    cand = {
        "features": len(cols) - 1,
        "espacial": _clean(r["gbdt"]),
        "temporal": _clean(t["gbdt"]),
        "ganho_auc_espacial": ganho,
        "ganho_auc_temporal": ganho_tmp,
        "ganho_auc_setor_ano": ganho_sa,
        "bootstrap_espacial": boot,
        "passa_da_margem": bool(ganho > margem),                                # regra fixada antes
        "passa_sem_a_epoca": bool(ganho_sa > margem and ganho_tmp > margem),    # critério acrescentado depois
    }
    cand["recomendado"] = cand["passa_da_margem"] and cand["passa_sem_a_epoca"]
    print(f"   {name} (+{len(cols) - 1 - n_base} features): espacial {r['gbdt']['auc']:.4f} "
          f"({ganho:+.4f}, IC95 [{boot['ic95'][0]:+.4f}, {boot['ic95'][1]:+.4f}]) | "
          f"dentro de setor e ano {ganho_sa:+.4f} | temporal {t['gbdt']['auc']:.4f} ({ganho_tmp:+.4f}) | "
          f"{'RECOMENDADO' if cand['recomendado'] else 'não recomendado'}", flush=True)
    return cand


def saved_gnn_cv(P: dict, result: dict) -> dict | None:
    """Validação espacial da rede de grafos já gravada pelo pipeline em `metricas.json`, se for dos mesmos dados.

    É o mesmo reaproveitamento do `--skip-cv` do pipeline. Só vale quando o arquivo tem a rede e
    o gradient boosting de lá bate, fold a fold, com o que este estudo acabou de calcular: mesma
    amostra, mesmos folds, mesmo modelo de comparação.
    """
    path = P["ml"] / "metricas.json"
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    same = (saved.get("n_treino") == result["n_treino"] and "auc_setor_ano" in saved.get("gnn", {})
            and np.allclose(saved["gbdt"]["auc_por_fold"], result["espacial"]["gbdt"]["auc_por_fold"], atol=1e-12))
    return saved["gnn"] if same else None


def run(source: str = "real", with_gnn: bool = True, bootstrap: int = 500, save_to: Path | None = None,
        report_to: Path | None = None, resume: bool = False, combos: bool = True,
        reuse_gnn_cv: bool = False, redo: tuple[str, ...] = ()) -> dict:
    """Roda o estudo sobre os extratos de `source` e grava `validacao.json`.

    `save_to` recebe uma cópia do JSON e `report_to`, o relatório em Markdown. Com `resume`, as
    etapas já gravadas no parcial são reaproveitadas. As etapas da rede de grafos ficam por
    último: são as mais caras, e tudo o que não depende delas já está em disco quando começam.
    `reuse_gnn_cv` aproveita a validação espacial da rede que o pipeline já gravou, quando é dos
    mesmos dados; nesse caso não há previsões da rede para o bootstrap contra o gradient boosting.
    `redo` lista etapas do parcial a refazer mesmo que já estejam concluídas.
    """
    t_start = time.time()
    P = pipeline.paths(source if config.PROFILE.key == "demo" else "real")
    report = json.loads((P["lake"] / "_relatorio.json").read_text())
    as_of = report["data_de_corte"]

    t0 = _step("Entradas: painel, features adotadas e candidatas")
    inputs = pipeline.load_inputs(P, candidates=True)
    train, y, store = inputs.train, inputs.y, inputs.store
    grupos = arms(store, combos)
    n_base = len(grupos["base"]) - 1
    use_gnn = with_gnn and config.PROFILE.use_gnn
    folds = evaluate.spatial_folds(inputs.blocks)
    blocks = inputs.blocks.to_numpy()
    meses = train["mes_estado"].to_numpy()
    year = evaluate.cohort_year(meses)
    print(f"   {len(train):,} linhas de treino; conjuntos de features: "
          + ", ".join(f"{k} ({len(v) - 1})" for k, v in grupos.items()) + f"  [{time.time() - t0:.0f}s]")

    # O que identifica os dados do parcial. Não cobre mudança de código nem de features adotadas:
    # depois de mexer nisso, rode sem --retomar.
    key = {"fonte": source, "data_de_corte": as_of, "n_treino": len(train), "taxa_sobrevivencia": float(y.mean()),
           "margem_de_troca": scoring.CHALLENGER_MARGIN}
    prog = Progress(P["ml"], key, len(train), resume)
    for step in redo:
        prog.forget(step)
    result = prog.result
    result["features"] = {k: len(v) - 1 for k, v in grupos.items()}
    truth_path = P["ml"] / "verdade.parquet"
    truth = pd.read_parquet(truth_path) if truth_path.exists() and source == "sintetico" else None

    # ---- 1. espaço -----------------------------------------------------------------------
    if not prog.has("espacial"):
        _step("1. Validação espacial do gradient boosting (5 folds de blocos H3)")
        cv = pipeline.spatial_cv(inputs, None, None, truth)
        esp = cv.pop("_res")
        if not config.PROFILE.use_gnn:        # sem rede neste perfil: é a mesma validação do pipeline
            (P["ml"] / "metricas.json").write_text(json.dumps(cv, indent=2))
        pipeline.print_cv(cv)
        result["espacial"] = {"gbdt": cv["gbdt"], "setor": cv["setor"],
                              "gbdt_cv_aleatoria_auc": cv["gbdt_cv_aleatoria_auc"]}
        result["teto_auc"] = cv["teto_auc"]
        result["por_setor"] = cv["por_setor"]
        result["calibracao_gbdt"] = evaluate.calibration_table(y, esp["oof"]["gbdt"])
        prog.pred["cnpj"], prog.pred["fold"] = train["cnpj"].to_numpy(), folds
        prog.pred["esp_gbdt"], prog.pred["esp_setor"] = esp["oof"]["gbdt"], esp["oof"]["setor"]
        prog.save("espacial")
        result = prog.result

    # ---- 2. referências ------------------------------------------------------------------
    if not prog.has("referencias"):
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
        prog.save("referencias")
        result = prog.result

    # ---- 3. tempo ------------------------------------------------------------------------
    if not prog.has("temporal"):
        _step("3. Validação temporal do gradient boosting (treina com o passado, prevê o ano)")
        tmp = evaluate.temporal_validate(train, TEST_YEARS, features=store.features)
        result["temporal"] = _clean(tmp)
        print("   lugar novo e ano futuro ao mesmo tempo:")
        et = evaluate.temporal_validate(train, TEST_YEARS, features=store.features, spatial=folds)
        result["espaco_tempo"] = _clean(et)
        for nome, r in (("temporal", tmp), ("espaço-tempo", et)):
            print(f"   {nome}: GBDT {r['gbdt']['auc']:.4f} ± {r['gbdt']['auc_dp']:.4f} | "
                  f"setor {r['setor']['auc']:.4f}")
        prog.pred["tmp_gbdt"], prog.pred["tmp_setor"] = tmp["pred"]["gbdt"], tmp["pred"]["setor"]
        prog.save("temporal")
        result = prog.result
    done = ~np.isnan(prog.vector("tmp_gbdt"))

    # ---- 4. incerteza --------------------------------------------------------------------
    if not prog.has("bootstrap"):
        _step(f"4. Bootstrap por blocos ({bootstrap} reamostragens)")
        boot = {"gbdt_menos_setor": evaluate.bootstrap_diff(y, prog.vector("esp_gbdt"), prog.vector("esp_setor"),
                                                             folds, blocks, bootstrap),
                "temporal_gbdt_menos_setor": evaluate.bootstrap_diff(
                    y[done], prog.vector("tmp_gbdt")[done], prog.vector("tmp_setor")[done], year[done],
                    meses[done], bootstrap)}
        result["bootstrap"] = boot
        for k, v in boot.items():
            print(f"   {k}: {v['diferenca']:+.4f}  IC95 [{v['ic95'][0]:+.4f}, {v['ic95'][1]:+.4f}]")
        prog.save("bootstrap")
        result = prog.result

    # ---- 5. rótulo -----------------------------------------------------------------------
    if inputs.est is not None and not prog.has("sensibilidade"):
        _step("5. Sensibilidade do rótulo: como tratar INAPTA")
        result["sensibilidade_inapta"] = label_sensitivity(inputs, as_of)
        prog.save("sensibilidade")
        result = prog.result

    # ---- 6. features candidatas ----------------------------------------------------------
    if not prog.has("candidatas"):
        _step("6. Features candidatas contra a base")
        base = {"espacial": result["espacial"]["gbdt"], "temporal": result["temporal"]["gbdt"],
                "oof": prog.vector("esp_gbdt")}
        if store.features != grupos["base"]:        # há grupo adotado: a base é reavaliada à parte
            b_esp = evaluate.cross_validate(train, inputs.blocks, verbose=False, features=grupos["base"])
            b_tmp = evaluate.temporal_validate(train, TEST_YEARS, features=grupos["base"], verbose=False)
            base = {"espacial": _clean(b_esp["gbdt"]), "temporal": _clean(b_tmp["gbdt"]), "oof": b_esp["oof"]["gbdt"]}
            print(f"   base: espacial {base['espacial']['auc']:.4f} | temporal {base['temporal']['auc']:.4f}")
        result["base"] = {"espacial": base["espacial"], "temporal": base["temporal"]}
        result.setdefault("candidatas", {})
        for nome, cols in grupos.items():
            if nome == "base" or nome in result["candidatas"]:
                continue
            result["candidatas"][nome] = _candidate(nome, cols, n_base, inputs, folds, base, bootstrap)
            prog.save()                              # cada conjunto leva minutos: grava um a um
            result = prog.result
        result["grupos_adotados"] = list(features.ADOPTED_GROUPS)
        result["grupos_recomendados"] = [k for k, v in result["candidatas"].items()
                                         if v["recomendado"] and k in features.CANDIDATE_GROUPS]
        prog.save("candidatas")
        result = prog.result

    # ---- 7. rede de grafos, por último ---------------------------------------------------
    if use_gnn:
        node_x, adj = pipeline.graph_inputs(inputs, True)
        saved = saved_gnn_cv(P, result) if reuse_gnn_cv and not prog.has("gnn_espacial") else None
        if saved is not None:
            _step("7. Rede de grafos: validação espacial reaproveitada do metricas.json do pipeline")
            result["espacial"]["gnn"] = saved
            result["espacial"]["gnn_reaproveitada_do_pipeline"] = True
            print(f"   GNN {saved['auc']:.4f} ± {saved['auc_dp']:.4f} (sem bootstrap contra o gradient boosting)")
            prog.save("gnn_espacial")
            result = prog.result
        if not prog.has("gnn_espacial"):
            _step("7. Rede de grafos: validação espacial")
            cv = pipeline.spatial_cv(inputs, node_x, adj, truth)
            esp = cv.pop("_res")
            (P["ml"] / "metricas.json").write_text(json.dumps(cv, indent=2))    # o pipeline reaproveita (--skip-cv)
            pipeline.print_cv(cv)
            result["espacial"]["gnn"] = cv["gnn"]
            result["bootstrap"]["gnn_menos_gbdt"] = evaluate.bootstrap_diff(
                y, esp["oof"]["gnn"], esp["oof"]["gbdt"], folds, blocks, bootstrap)
            prog.pred["esp_gnn"] = esp["oof"]["gnn"]
            prog.save("gnn_espacial")
            result = prog.result
        if not prog.has("gnn_temporal"):
            _step("8. Rede de grafos: validação temporal")
            tmp = evaluate.temporal_validate(train, TEST_YEARS, node_x, adj, features=store.features)
            result["temporal"]["gnn"] = _clean(tmp)["gnn"]
            result["bootstrap"]["temporal_gnn_menos_gbdt"] = evaluate.bootstrap_diff(
                y[done], tmp["pred"]["gnn"][done], tmp["pred"]["gbdt"][done], year[done], meses[done], bootstrap)
            prog.pred["tmp_gnn"] = tmp["pred"]["gnn"]
            prog.save("gnn_temporal")
            result = prog.result
        for k in ("gnn_menos_gbdt", "temporal_gnn_menos_gbdt"):
            if k in result["bootstrap"]:
                v = result["bootstrap"][k]
                print(f"   {k}: {v['diferenca']:+.4f}  IC95 [{v['ic95'][0]:+.4f}, {v['ic95'][1]:+.4f}]")

    result["resumo_app"] = app_summary(result)
    result["bootstrap_reamostragens"] = bootstrap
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
    ap.add_argument("--retomar", action="store_true", help="reaproveita as etapas já gravadas no parcial")
    ap.add_argument("--refazer", default="",
                    help="com --retomar: etapas a refazer, separadas por vírgula (espacial, referencias, temporal, "
                         "bootstrap, sensibilidade, candidatas, gnn_espacial, gnn_temporal)")
    ap.add_argument("--sem-combinacoes", action="store_true",
                    help="avalia cada grupo candidato sozinho, sem as combinações (dois conjuntos a menos)")
    ap.add_argument("--reaproveitar-gnn-espacial", action="store_true",
                    help="usa a validação espacial da rede já gravada pelo pipeline, se for dos mesmos dados")
    ap.add_argument("--threads", type=int, default=0,
                    help="limite de threads do treino (0 = todas); use em máquina compartilhada")
    ap.add_argument("--registrar", default=None, help="grava também uma cópia do resultado neste arquivo")
    ap.add_argument("--relatorio", default=None, help="grava o relatório em Markdown neste arquivo")
    a = ap.parse_args(argv)
    args = (a.source, not a.sem_gnn, a.bootstrap, Path(a.registrar) if a.registrar else None,
            Path(a.relatorio) if a.relatorio else None, a.retomar, not a.sem_combinacoes,
            a.reaproveitar_gnn_espacial, tuple(x for x in a.refazer.split(",") if x))
    if a.threads > 0:
        # Com mais threads do que núcleos livres, as do OpenMP passam o tempo esperando umas pelas outras.
        import torch
        from threadpoolctl import threadpool_limits

        torch.set_num_threads(a.threads)
        with threadpool_limits(limits=a.threads):
            run(*args)
    else:
        run(*args)


if __name__ == "__main__":
    main()
