"""Sessão 1: metadados, asserts, tabelas de atalhos, divisão por lesão. Uso: python -m src.sessao1_dados"""
from pathlib import Path
from . import config, dados

ids = [p.stem for p in (config.DATA / "raw" / "images").glob("*.jpg")]
meta = dados.carregar_metadados(ids_imagens=ids)
print("sha256 metadados:", dados.sha256(config.DATA / "raw" / "HAM10000_metadata.csv"))
print("NaN por coluna:\n", meta.isna().sum().to_string())
print("age NaN:", meta.age.isna().sum(), "| sex unknown:", (meta.sex == "unknown").sum(), "| localization unknown:", (meta.localization == "unknown").sum())

tabs = dados.tabelas_atalhos(meta)
for col, (cont, prop) in tabs.items():
    print(f"\n{col} x dx (contagem)\n", cont.to_string(), f"\n{col} x dx (proporção por linha)\n", prop.to_string())

meta = dados.dividir(meta)
ct = dados.checar_divisao(meta)
ct.to_csv(config.RESULTADOS / "tabelas" / "divisao_contagem_por_classe.csv")
print("\nContagem por classe e conjunto (imagens)\n", ct.to_string())
n = meta.conjunto.value_counts()
l = meta.groupby("conjunto").lesion_id.nunique()
print("\nImagens:", n.to_dict(), {k: round(v / len(meta), 4) for k, v in n.items()})
print("Lesões:", l.to_dict())
dados.salvar_splits(meta)
print("\nsha256 dos splits:")
for nome in ("train", "val", "test"):
    print(nome, dados.sha256(config.DATA / "splits" / f"{nome}.csv"))
