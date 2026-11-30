"""Sessão 4, passo de congelamento: limiares da seção 10.4 escolhidos SÓ na validação (lê *_val.csv; o teste não é lido).
Saída: results/tabelas/limiares_validacao.csv (entra no commit/tag pre-teste)."""
import pandas as pd

from . import avaliacao as av, config

MODELOS = [("svm", [42]), ("rf", [42]), ("cnn", list(config.SEMENTES_CNN))]


def main():
    linhas = []
    for modelo, sementes in MODELOS:
        for s in sementes:
            for nivel in (1, 2):                      # modelo treinado direto no binário
                df = av.ler_pred(modelo, nivel, s, "val")
                y, p = df.y_true.values, df.iloc[:, df.columns.get_loc(av.colunas_prob(df)[1])].values
                t = av.limiar_para(nivel, y, p)
                pr = (p >= t).astype(int)
                linhas.append(dict(modelo=modelo, nivel=nivel, seed=s, origem="direto", regra="sens>=0,85" if nivel == 1 else "youden",
                                   limiar=t, sens_val=((pr == 1) & (y == 1)).sum() / (y == 1).sum(),
                                   espec_val=((pr == 0) & (y == 0)).sum() / (y == 0).sum()))
            df3 = av.ler_pred(modelo, 3, s, "val")    # colapso 7 -> binário (seção 10.5), mesmo procedimento
            P3 = df3[av.colunas_prob(df3)].values
            for nivel in (1, 2):
                y = av.y_colapso(df3.y_true.values, nivel)
                p = av.prob_positiva(P3, nivel, colapso=True)
                t = av.limiar_para(nivel, y, p)
                pr = (p >= t).astype(int)
                linhas.append(dict(modelo=modelo, nivel=nivel, seed=s, origem="colapso", regra="sens>=0,85" if nivel == 1 else "youden",
                                   limiar=t, sens_val=((pr == 1) & (y == 1)).sum() / (y == 1).sum(),
                                   espec_val=((pr == 0) & (y == 0)).sum() / (y == 0).sum()))
    out = pd.DataFrame(linhas)
    out.to_csv(config.RESULTADOS / "tabelas" / "limiares_validacao.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
