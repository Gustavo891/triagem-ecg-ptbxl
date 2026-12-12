"""Curvas de confiabilidade da CNN 1D no teste, antes e depois do Platt (figuras/calibracao_cnn1d.png)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
CORES = {"sem calibração": "#9AA3AF", "calibrado (Platt)": "#B23A31"}


def main() -> None:
    curva = pd.read_csv("resultados/resultado_calibracao_curva.csv")
    ece = pd.read_csv("resultados/resultado_calibracao.csv", index_col=0)
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.9), sharey=True)
    for classe, ax in zip(CLASSES, axes):
        ax.plot([0, 1], [0, 1], ":", color="#6B7280", label="calibração perfeita")
        for versao, cor in CORES.items():
            d = curva[(curva.Classe == classe) & (curva["Versão"] == versao)]
            ax.plot(d.prevista, d.real, "o-", color=cor, ms=4, lw=2.2, label=versao)
        a, b = ece.loc[classe, "ECE sem calibração"], ece.loc[classe, "ECE calibrado (Platt)"]
        ax.set_title(f"{classe}   ECE {a:.3f} → {b:.3f}".replace(".", ","), fontsize=11)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xlabel("probabilidade prevista")
    axes[0].set_ylabel("fração real com a condição")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig("figuras/calibracao_cnn1d.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
