"""Sessão 5: monta o notebook_final.ipynb e o relatório (results/relatorio.md, .docx e .pdf).

Usa os mesmos blocos de texto (src/sessao5_textos.py) e as mesmas funções de tabela e figura
(src/relatorio.py) nos dois produtos, então os números coincidem. Não treina nada.

Uso: python src/sessao5_montar.py [--executar]
"""
import re
import subprocess
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from src import relatorio as rel  # noqa: E402
from src.sessao5_textos import B  # noqa: E402

TITULOS = {
    "dados": "Dados", "atalhos": "Atalhos: coleção de origem e confirmação do diagnóstico", "divisao": "Divisão por lesão",
    "preproc": "Pré-processamento", "classico": "Pipeline clássico", "cnn": "Pipeline CNN", "avaliacao_metodos": "Avaliação",
    "res_validacao": "Desempenho na validação", "res_principal": "Resultados no teste", "res_formulacoes": "Comparação entre as formulações",
    "res_lesao": "Avaliação por lesão", "res_estatistica": "Análise estatística", "res_limiar": "Limiares, curvas ROC e matrizes de confusão",
    "res_colapso": "Experimento de colapso 7 → binário", "res_colecao": "Desempenho por coleção de origem e por confirmação",
    "res_erros": "Análise de erros", "res_sanidade": "Sanidade", "disc_pergunta": "Resposta à pergunta de pesquisa",
    "limitacoes": "Limitações", "intro_clinico": "Problema clínico", "intro_pergunta": "Pergunta de pesquisa", "intro_formulacoes": "As três formulações",
    "scripts": "Scripts que geraram os resultados",
}

B["scripts"] = [("md", """O notebook e o relatório só leem resultados salvos em results/. Os scripts que os geraram, em src/, rodaram pela fila do cluster Heisenberg: sessao1_dados.py e preprocessamento.py (divisão, tabelas de atalhos e imagens tratadas), sessao2_features.py e sessao2_modelos.py (segmentação, features, SVM e Random Forest), sessao3_cnn.py (as 9 CNN), sessao3_comparacao.py e sessao3_reavalia_v1.py (comparação v1 e v2), sessao4_limiares.py (limiares da validação), sessao4_teste.py (inferência no teste) e sessao4_avaliacao.py (métricas, intervalos, testes pareados, colapso, coleções e erros).""")]

NB_LAYOUT = [
    ("2. Introdução", ["intro_clinico", "intro_pergunta", "intro_formulacoes"]),
    ("3. Dataset, distribuição das classes e análise de atalhos", ["dados", "atalhos"]),
    ("4. Divisão por lesão e checagens", ["divisao"]),
    ("5. Pré-processamento", ["preproc"]),
    ("6. Pipeline clássico", ["classico"]),
    ("7. Pipeline CNN", ["cnn", "scripts"]),
    ("8. Resultados no teste", ["avaliacao_metodos", "res_validacao", "res_principal", "res_formulacoes", "res_lesao", "res_limiar", "res_colecao", "res_sanidade"]),
    ("9. Análise estatística", ["res_estatistica"]),
    ("10. Experimento de colapso 7 → binário", ["res_colapso"]),
    ("11. Análise de erros", ["res_erros"]),
    ("12. Discussão e limitações", ["disc_pergunta", "limitacoes"]),
    ("13. Conclusão", ["conclusao"]),
    ("14. Referências", ["referencias"]),
]
REL_LAYOUT = [
    ("1. Introdução", ["intro_clinico", "intro_pergunta", "intro_formulacoes"]),
    ("2. Métodos", ["dados", "atalhos", "divisao", "preproc", "classico", "cnn", "avaliacao_metodos", "scripts"]),
    ("3. Resultados", ["res_validacao", "res_principal", "res_formulacoes", "res_lesao", "res_estatistica", "res_limiar", "res_colapso", "res_colecao", "res_erros", "res_sanidade"]),
    ("4. Discussão", ["disc_pergunta", "limitacoes"]),
    ("5. Conclusão", ["conclusao"]),
    ("Referências", ["referencias"]),
]
SEM_SUBTITULO = {"conclusao", "referencias", "resumo"}

CELULA_CONFERENCIA = '''# Conferência: recalcula a BACC por imagem a partir das predições salvas e compara com results/metricas.csv
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
m = pd.read_csv(rel.RES / "metricas.csv")
linhas = []
for nivel, sem in rel.SEMENTE_MEDIANA.items():
    for modelo, seed in [("cnn", sem), ("rf", 42), ("svm", 42)]:
        p = pd.read_csv(rel.RES / "predicoes" / f"{modelo}_nivel{nivel}_seed{seed}_test.csv")
        recalc = balanced_accuracy_score(p.y_true, p.y_pred)
        salvo = m[(m.modelo == modelo) & (m.nivel == nivel) & (m.seed.astype(str) == str(seed)) & (m.unidade == "imagem")].bacc.iloc[0]
        assert abs(recalc - salvo) < 1e-9, (modelo, nivel, recalc, salvo)
        linhas.append([nivel, modelo, seed, len(p), round(recalc, 4), round(salvo, 4)])
pd.DataFrame(linhas, columns=["nível", "modelo", "semente", "linhas", "BACC recalculada", "BACC em metricas.csv"])'''


class Contador:
    tab = 0
    fig = 0


def _item_nb(it, cel):
    if it[0] == "md":
        cel.append(new_markdown_cell(it[1]))
    elif it[0] == "tab":
        Contador.tab += 1
        cel.append(new_markdown_cell(f"*Tabela {Contador.tab}. {it[2]}*"))
        cel.append(new_code_cell(f"# Tabela {Contador.tab}: {it[2]}\nrel.mostrar(rel.{it[1]}())"))
    elif it[0] == "fig":
        Contador.fig += 1
        cel.append(new_markdown_cell(f"*Figura {Contador.fig}. {it[3]}*"))
        if it[1] == "png":
            cel.append(new_code_cell(f"# Figura {Contador.fig}: {it[3]}\nrel.mostrar_png({it[2]!r})"))
        else:
            cel.append(new_code_cell(f"# Figura {Contador.fig}: {it[3]}\nrel.mostrar_fig(rel.{it[2]}())"))


def montar_notebook():
    Contador.tab = Contador.fig = 0
    cel = []
    cel.append(new_markdown_cell("""# Classificação de lesões de pele em dermatoscopia (HAM10000): features clássicas e CNN em três formulações

Autor: Victor Emanuel (Manuli), graduação em Ciência, Tecnologia e Inovação, Ilum Escola de Ciência (CNPEM)

Disciplina: Processamento de Linguagem Natural e de Imagens

Data: 23/11/2026

## 1. Resumo

""" + B["resumo"][0][1]))
    cel.append(new_code_cell("""# Prepara o ambiente: este notebook só lê resultados salvos em results/ e não treina nada
import sys
from pathlib import Path
RAIZ = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(RAIZ))
from src import relatorio as rel"""))
    for titulo, blocos in NB_LAYOUT:
        cel.append(new_markdown_cell(f"## {titulo}"))
        for b in blocos:
            if b not in SEM_SUBTITULO:
                cel.append(new_markdown_cell(f"### {TITULOS[b]}"))
            for it in B[b]:
                _item_nb(it, cel)
            if b == "res_principal":
                cel.append(new_markdown_cell("A célula abaixo recalcula a BACC por imagem dos modelos principais a partir das predições de teste salvas e confere com results/metricas.csv."))
                cel.append(new_code_cell(CELULA_CONFERENCIA.replace("pd.DataFrame(linhas", "rel.mostrar(pd.DataFrame(linhas") + ")"))
    nb = new_notebook(cells=cel, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                           "language_info": {"name": "python"}})
    caminho = RAIZ / "notebook_final.ipynb"
    nbformat.write(nb, caminho)
    return caminho


# ---------------------------------------------------------------- relatório
def _md_tabela(df):
    cols = [str(c) for c in df.columns]
    lin = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lin.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lin)


def montar_relatorio():
    Contador.tab = Contador.fig = 0
    partes = ["# Classificação de lesões de pele em dermatoscopia (HAM10000): features clássicas e CNN em três formulações", "",
              "Autor: Victor Emanuel (Manuli), graduação em Ciência, Tecnologia e Inovação, Ilum Escola de Ciência (CNPEM)", "",
              "Disciplina: Processamento de Linguagem Natural e de Imagens. Data: 23/11/2026", "", "## Resumo", "", B["resumo"][0][1], ""]
    estrutura = [("h2", "Resumo", B["resumo"][0][1], None)]
    docx_itens = [("h1", "Classificação de lesões de pele em dermatoscopia (HAM10000): features clássicas e CNN em três formulações"),
                  ("p", "Autor: Victor Emanuel (Manuli), graduação em Ciência, Tecnologia e Inovação, Ilum Escola de Ciência (CNPEM)"),
                  ("p", "Disciplina: Processamento de Linguagem Natural e de Imagens. Data: 23/11/2026"),
                  ("h2", "Resumo"), ("p", B["resumo"][0][1])]
    for titulo, blocos in REL_LAYOUT:
        partes += [f"## {titulo}", ""]
        docx_itens.append(("h2", titulo))
        for b in blocos:
            if b not in SEM_SUBTITULO:
                partes += [f"### {TITULOS[b]}", ""]
                docx_itens.append(("h3", TITULOS[b]))
            for it in B[b]:
                if it[0] == "md":
                    partes += [it[1], ""]
                    docx_itens.append(("p", it[1]))
                elif it[0] == "tab":
                    Contador.tab += 1
                    df = getattr(rel, it[1])()
                    partes += [f"Tabela {Contador.tab}. {it[2]}", "", _md_tabela(df), ""]
                    docx_itens.append(("cap", f"Tabela {Contador.tab}. {it[2]}"))
                    docx_itens.append(("tab", df))
                elif it[0] == "fig":
                    Contador.fig += 1
                    if it[1] == "png":
                        arq = rel.FIG / it[2]
                    else:
                        arq = rel.FIG / f"relatorio_{it[2]}.png"
                        fig = getattr(rel, it[2])()
                        fig.savefig(arq, dpi=130)
                    partes += [f"![Figura {Contador.fig}. {it[3]}](figuras/{arq.name})", "", f"Figura {Contador.fig}. {it[3]}", ""]
                    docx_itens.append(("fig", arq, f"Figura {Contador.fig}. {it[3]}"))
    (rel.RES / "relatorio.md").write_text("\n".join(partes), encoding="utf-8")
    _docx(docx_itens)


def _docx(itens):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    d = Document()
    sec = d.sections[0]
    sec.left_margin = sec.right_margin = Cm(2)
    sec.top_margin = sec.bottom_margin = Cm(2)
    st = d.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    for h in ("Heading 1", "Heading 2", "Heading 3"):
        d.styles[h].font.name = "Times New Roman"
        d.styles[h].element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    for k, it in enumerate(itens):
        t = it[0]
        if t == "h1":
            d.add_heading(it[1], 1)
        elif t == "h2":
            d.add_heading(it[1], 2)
        elif t == "h3":
            d.add_heading(it[1], 3)
        elif t == "p":
            for par in it[1].split("\n\n"):
                for linha in par.split("\n"):
                    if linha.strip():
                        p = d.add_paragraph(linha.strip())
                        p.paragraph_format.space_after = Pt(6)
                        p.paragraph_format.alignment = 3
        elif t == "cap":
            p = d.add_paragraph(it[1])
            p.paragraph_format.keep_with_next = True
            p.runs[0].italic = True
            p.runs[0].font.size = Pt(10)
        elif t == "tab":
            df = it[1]
            n = len(df.columns)
            tb = d.add_table(rows=1, cols=n)
            tb.style = "Table Grid"
            tb.alignment = WD_TABLE_ALIGNMENT.CENTER
            tam = Pt(8) if n <= 6 else Pt(7)
            for j, c in enumerate(df.columns):
                cel = tb.rows[0].cells[j]
                cel.text = str(c)
                for r in cel.paragraphs[0].runs:
                    r.bold = True
                    r.font.size = tam
            for _, row in df.iterrows():
                cs = tb.add_row().cells
                for j, v in enumerate(row.values):
                    cs[j].text = str(v)
                    for r in cs[j].paragraphs[0].runs:
                        r.font.size = tam
            d.add_paragraph()
        elif t == "fig":
            d.add_picture(str(it[1]), width=Cm(16))
            d.paragraphs[-1].alignment = 1
            p = d.add_paragraph(it[2])
            p.alignment = 1
            p.runs[0].italic = True
            p.runs[0].font.size = Pt(10)
    d.save(rel.RES / "relatorio.docx")
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(rel.RES), str(rel.RES / "relatorio.docx")], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def executar(caminho):
    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor
    nb = nbformat.read(caminho, as_version=4)
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(RAIZ)}})
    nbformat.write(nb, caminho)


if __name__ == "__main__":
    c = montar_notebook()
    montar_relatorio()
    if "--executar" in sys.argv:
        executar(c)
    print("ok", c)
