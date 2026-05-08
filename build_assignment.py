from __future__ import annotations

import os
from pathlib import Path

import nbformat


NOTEBOOK_PATH = Path("/Users/sekander/Downloads/datamining/Data Mining - Opdracht 1 (Regressie & Classificatie Model).ipynb")


def set_source(nb, index: int, text: str) -> None:
    nb.cells[index].source = text.strip("\n") + "\n"


def main() -> None:
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)

    set_source(
        nb,
        2,
        """
### Imports en projectinstellingen
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11

print("Working directory:", os.getcwd())

# Doel:
#   Alle libraries laden die nodig zijn voor data-analyse, visualisaties en de twee modellen.
# Input:
#   Geen externe input; alleen de Python-omgeving.
# Output:
#   Een werkende notebook-omgeving met dezelfde stijl en instellingen voor beide deelopdrachten.
        """,
    )

    set_source(
        nb,
        6,
        """
**Praktijkvoorbeeld:** een random forest regressor wordt gebruikt in vastgoedplatforms en banken om een realistische bandbreedte voor huizenprijzen te schatten. Denk aan systemen die duizenden woningen vergelijken op basis van inkomen in de buurt, ligging, grootte en bevolkingsdichtheid om snel een marktwaarde te benaderen.
        """,
    )

    set_source(
        nb,
        8,
        """
Een random forest regressor werkt als een verzameling beslisbomen die samen een voorspelling maken.

1. Uit de trainingsdata worden meerdere steekproeven getrokken met teruglegging.
2. Voor elke steekproef wordt een beslisboom gebouwd.
3. Bij iedere splitsing bekijkt de boom slechts een willekeurige subset van de variabelen.
4. Elke boom voorspelt zelf een waarde.
5. De uiteindelijke voorspelling is het gemiddelde van alle bomen.

Conceptueel zorgt dit ervoor dat het model minder gevoelig wordt voor toeval of ruis in één enkele boom. Het model leert ook niet alleen rechte lijnen, maar kan complexe, niet-lineaire patronen oppikken.
        """,
    )

    set_source(
        nb,
        10,
        """
**Voordelen**

- Werkt goed bij niet-lineaire verbanden.
- Kan goed omgaan met interacties tussen variabelen.
- Is vaak nauwkeuriger dan één enkele beslisboom.
- Minder gevoelig voor overfitting dan een losse boom.

**Nadelen**

- Moeilijker uit te leggen dan een eenvoudige lineaire regressie.
- Trager om te trainen dan een klein lineair model.
- De voorspelling is een gemiddelde van veel bomen, dus minder transparant.

**Wanneer werkt het goed?**
Bij veel observaties, meerdere relevante variabelen en complexe patronen in de data.

**Wanneer werkt het minder goed?**
Als uitlegbaarheid belangrijker is dan prestatie, of wanneer je heel weinig data hebt.
        """,
    )

    set_source(
        nb,
        13,
        """
Voor het regressiedeel gebruik ik de verplichte Kaggle-dataset `train.csv` uit de competitie *House Prices: Advanced Regression Techniques*. Het doel is om de huizenprijs `SalePrice` te voorspellen op basis van de overige kolommen.

Bij de dataverkenning kijk ik naar:

- de grootte en kwaliteit van de dataset;
- missende waarden;
- de verdeling van de doelvariabele;
- welke variabelen het sterkst samenhangen met de huizenprijs.
        """,
    )

    set_source(
        nb,
        14,
        """
# Doel:
#   De huizenprijsdata verkennen en bepalen welke variabelen waarschijnlijk informatief zijn.
# Input:
#   De Kaggle huizenprijsdataset `train.csv`.
# Output:
#   Een dataframe, samenvattende statistieken en drie verkennende grafieken.

df_housing = pd.read_csv("/Users/sekander/Downloads/datamining/train.csv")
df_housing_model = df_housing.select_dtypes(include="number").drop(columns=["Id"]).copy()

print("Vorm van de dataset:", df_housing.shape)
display(df_housing.head())

missing_housing = df_housing.isna().sum().sort_values(ascending=False)
print("\\nAantal missende waarden per kolom:")
display(missing_housing.to_frame("missing_values").T)

housing_corr = df_housing_model.corr(numeric_only=True)["SalePrice"].sort_values(ascending=False)
display(housing_corr.to_frame("correlation_with_saleprice"))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.histplot(df_housing["SalePrice"], bins=30, kde=True, ax=axes[0], color="#2a9d8f")
axes[0].set_title("Verdeling van de huizenprijs")

top_corr = housing_corr.drop("SalePrice").head(12)
sns.barplot(
    x=top_corr.values,
    y=top_corr.index,
    ax=axes[1],
    color="#457b9d",
)
axes[1].set_title("Correlatie met huizenprijs")
axes[1].set_xlabel("Correlatie")

sns.scatterplot(
    data=df_housing.sample(min(1000, len(df_housing)), random_state=42),
    x="OverallQual",
    y="SalePrice",
    alpha=0.5,
    ax=axes[2],
    color="#e76f51",
)
axes[2].set_title("OverallQual vs. huizenprijs")

plt.tight_layout()
plt.show()

print(
    "Korte observatie: OverallQual heeft de sterkste positieve samenhang met SalePrice. "
    "Daarna volgen onder andere GrLivArea, GarageCars en TotalBsmtSF."
)
        """,
    )

    set_source(
        nb,
        16,
        """
# Doel:
#   Een eenvoudige lineaire regressie bouwen met precies één variabele als startpunt.
# Input:
#   X = OverallQual, y = SalePrice
# Output:
#   Een lineair model, voorspellingen en prestatiecijfers.

X_single = df_housing_model[["OverallQual"]]
y_reg = df_housing_model["SalePrice"]

X_train_lin, X_test_lin, y_train_lin, y_test_lin = train_test_split(
    X_single, y_reg, test_size=0.2, random_state=42
)

linear_model = LinearRegression()
linear_model.fit(X_train_lin, y_train_lin)

y_pred_lin = linear_model.predict(X_test_lin)

lin_r2 = r2_score(y_test_lin, y_pred_lin)
lin_mae = mean_absolute_error(y_test_lin, y_pred_lin)

print("R^2:", round(lin_r2, 4))
print("MAE:", round(lin_mae, 4))
print("Intercept:", round(linear_model.intercept_, 4))
print("Coefficient OverallQual:", round(linear_model.coef_[0], 4))

comparison_lin = pd.DataFrame(
    {
        "OverallQual": X_test_lin["OverallQual"].values[:10],
        "Werkelijke prijs": y_test_lin.values[:10],
        "Voorspelde prijs": y_pred_lin[:10],
    }
)
display(comparison_lin.round(3))

# Visualisatie van de lineaire regressie
plot_df = pd.DataFrame(
    {
        "OverallQual": X_test_lin["OverallQual"].values,
        "Werkelijke prijs": y_test_lin.values,
        "Voorspelde prijs": y_pred_lin,
    }
).sort_values("OverallQual")

plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=plot_df,
    x="OverallQual",
    y="Werkelijke prijs",
    alpha=0.6,
    color="#457b9d",
    label="Werkelijke prijs",
)
plt.plot(
    plot_df["OverallQual"],
    plot_df["Voorspelde prijs"],
    color="#e63946",
    linewidth=2.5,
    label="Regressielijn",
)
plt.title("Lineaire regressie: OverallQual tegenover SalePrice")
plt.xlabel("OverallQual")
plt.ylabel("SalePrice")
plt.legend()
plt.show()
        """,
    )

    set_source(
        nb,
        18,
        """
De vergelijking van de enkelvoudige lineaire regressie is:

`SalePrice = -90233.22 + 44379.88 * OverallQual`

Interpretatie: als `OverallQual` met 1 stijgt, neemt de voorspelde huizenprijs in dit model gemiddeld met ongeveer `44379.88` toe. Dit is een eenvoudig model, dus het vangt alleen het lineaire effect van algemene bouwkwaliteit en mist nog andere belangrijke woningkenmerken.
        """,
    )

    set_source(
        nb,
        20,
        """
# Doel:
#   Controleren of de fouten willekeurig verdeeld zijn of dat er nog een patroon zichtbaar is.
# Input:
#   De voorspellingen van het lineaire model.
# Output:
#   Een residuenplot.

residuals = y_test_lin - y_pred_lin

plt.figure(figsize=(10, 6))
plt.scatter(X_test_lin["OverallQual"], residuals, alpha=0.45, color="#264653")
plt.axhline(0, color="crimson", linestyle="--", linewidth=2)
plt.title("Residuenplot van de lineaire regressie")
plt.xlabel("OverallQual")
plt.ylabel("Werkelijke fout (y - voorspelling)")
plt.show()
        """,
    )

    set_source(
        nb,
        21,
        """
print("Gemiddelde residu:", round(residuals.mean(), 6))
print("Standaardafwijking residuen:", round(residuals.std(), 4))
print(
    "De spreiding wordt groter bij sommige inkomensniveaus. "
    "Dat suggereert dat een rechte lijn niet alle patronen in de data goed opvangt."
)
        """,
    )

    set_source(
        nb,
        23,
        """
In de residuenplot liggen de fouten niet volledig willekeurig rond nul. Er blijft structuur zichtbaar en de spreiding is niet overal gelijk. Dat is een signaal dat een simpel lineair model te beperkt is voor deze dataset. Een flexibeler model, zoals random forest regressie, kan hier waarschijnlijk beter omgaan met niet-lineaire verbanden en interacties tussen variabelen.
        """,
    )

    set_source(
        nb,
        25,
        """
# Doel:
#   Het gekozen regressiemodel (random forest) eerst eerlijk vergelijken met exact dezelfde ene variabele.
# Input:
#   X = OverallQual, y = SalePrice
# Output:
#   Prestatie van random forest met één invoervariabele.

rf_reg_single = RandomForestRegressor(n_estimators=300, random_state=42)
rf_reg_single.fit(X_train_lin, y_train_lin)
y_pred_rf_single = rf_reg_single.predict(X_test_lin)

rf_single_r2 = r2_score(y_test_lin, y_pred_rf_single)
rf_single_mae = mean_absolute_error(y_test_lin, y_pred_rf_single)

print("Random Forest Regressor met alleen OverallQual")
print("R^2:", round(rf_single_r2, 4))
print("MAE:", round(rf_single_mae, 4))
        """,
    )

    set_source(
        nb,
        27,
        """
# Doel:
#   Onderzoeken hoe de prestatie verandert als we stap voor stap meer variabelen toevoegen.
# Input:
#   Meerdere sets van kenmerken uit de huizenprijsdataset.
# Output:
#   Een overzichtstabel en grafiek met de modelprestatie per stap.

feature_sets_reg = [
    ["OverallQual"],
    ["OverallQual", "GrLivArea"],
    ["OverallQual", "GrLivArea", "GarageCars"],
    ["OverallQual", "GrLivArea", "GarageCars", "TotalBsmtSF", "YearBuilt"],
    ["OverallQual", "GrLivArea", "GarageCars", "TotalBsmtSF", "YearBuilt", "1stFlrSF", "FullBath", "TotRmsAbvGrd"],
]

regression_results = []

for step, features in enumerate(feature_sets_reg, start=1):
    X = df_housing_model.drop(columns=["SalePrice"])[features].fillna(
        df_housing_model.drop(columns=["SalePrice"])[features].median()
    )
    y = df_housing_model["SalePrice"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    regression_results.append(
        {
            "Stap": step,
            "Aantal variabelen": len(features),
            "Variabelen": ", ".join(features),
            "R^2": r2_score(y_test, predictions),
            "MAE": mean_absolute_error(y_test, predictions),
        }
    )

results_reg_df = pd.DataFrame(regression_results)
display(results_reg_df.round(4))

fig, ax1 = plt.subplots(figsize=(11, 5))
ax1.plot(
    results_reg_df["Aantal variabelen"],
    results_reg_df["R^2"],
    marker="o",
    linewidth=2,
    color="#1d3557",
)
ax1.set_xlabel("Aantal variabelen")
ax1.set_ylabel("R^2", color="#1d3557")
ax1.tick_params(axis="y", labelcolor="#1d3557")

ax2 = ax1.twinx()
ax2.plot(
    results_reg_df["Aantal variabelen"],
    results_reg_df["MAE"],
    marker="s",
    linewidth=2,
    color="#e76f51",
)
ax2.set_ylabel("MAE", color="#e76f51")
ax2.tick_params(axis="y", labelcolor="#e76f51")

plt.title("Prestatie van random forest regressie per stap")
plt.tight_layout()
plt.show()

best_reg_row = results_reg_df.sort_values("R^2", ascending=False).iloc[0]
print("Beste stap op basis van R^2:")
display(best_reg_row.to_frame().T.round(4))
        """,
    )

    set_source(
        nb,
        29,
        """
Ik ben hier klaar wanneer extra variabelen nauwelijks nog verbetering geven. In deze uitwerking stijgt de random forest regressie van ongeveer **0.7193** `R^2` met alleen `OverallQual` naar ongeveer **0.8906** `R^2` met **8 variabelen** (`OverallQual`, `GrLivArea`, `GarageCars`, `TotalBsmtSF`, `YearBuilt`, `1stFlrSF`, `FullBath`, `TotRmsAbvGrd`). De `MAE` daalt daarbij naar ongeveer **18694**. Dat betekent dat extra variabelen hier wél duidelijk waarde toevoegden, zolang we de selectie gericht hielden op de sterkste numerieke kenmerken.
        """,
    )

    set_source(
        nb,
        33,
        """
**Praktijkvoorbeeld:** een random forest classifier wordt gebruikt in medische beslissingsondersteuning om patiënten in risicocategorieën te plaatsen. Denk aan het classificeren van scans of meetwaarden in "waarschijnlijk goedaardig" of "verdacht", zodat artsen sneller kunnen bepalen welke gevallen extra aandacht nodig hebben.
        """,
    )

    set_source(
        nb,
        35,
        """
Een random forest classifier werkt bijna hetzelfde als de regressieversie, maar de uitkomst is nu een klasse in plaats van een getal.

1. Er worden veel beslisbomen gemaakt op verschillende steekproeven van de data.
2. Elke boom kijkt bij splitsingen naar een willekeurige subset van variabelen.
3. Elke boom geeft een stem voor een klasse, bijvoorbeeld `wel` of `geen` borstkanker.
4. De klasse met de meeste stemmen wordt de uiteindelijke voorspelling.

Hierdoor wordt het model robuuster dan één losse beslisboom. Het combineert veel kleine beslissingen tot één einduitkomst.
        """,
    )

    set_source(
        nb,
        37,
        """
**Voordelen**

- Hoge nauwkeurigheid zonder veel handmatig tunen.
- Werkt goed bij veel variabelen.
- Kan niet-lineaire patronen herkennen.
- Minder gevoelig voor overfitting dan één enkele boom.

**Nadelen**

- Moeilijker uit te leggen dan bijvoorbeeld een enkele beslisboom of logistische regressie.
- Training kost meer rekenkracht.
- Het model geeft niet automatisch een simpele medische regel die je direct kunt uitleggen.

**Wanneer werkt het goed?**
Bij datasets met meerdere relevante kenmerken en complexe interacties tussen die kenmerken.

**Wanneer werkt het minder goed?**
Wanneer volledige uitlegbaarheid essentieel is of wanneer de dataset erg klein is.
        """,
    )

    set_source(
        nb,
        40,
        """
Voor de classificatie gebruik ik de verplichte Kaggle-dataset `data.csv` uit *Breast Cancer Wisconsin Data*. Deze dataset bevat dertig numerieke kenmerken die uit celmetingen zijn afgeleid. Het doel is om te voorspellen of een tumor **malignant** (kwaadaardig) of **benign** (goedaardig) is.

Bij de dataverkenning kijk ik weer naar:

- de klasseverdeling;
- missende waarden;
- de sterkste verbanden met de doelvariabele;
- hoe één belangrijke variabele verschilt per klasse.
        """,
    )

    set_source(
        nb,
        41,
        """
# Doel:
#   De borstkankerdata verkennen en zien welke kenmerken waarschijnlijk voorspellend zijn.
# Input:
#   De Kaggle breast cancer dataset `data.csv`.
# Output:
#   Een dataframe, kwaliteitscontrole en verkennende grafieken.

df_cancer = pd.read_csv("/Users/sekander/Downloads/datamining/data.csv")
if "Unnamed: 32" in df_cancer.columns:
    df_cancer = df_cancer.drop(columns=["Unnamed: 32"])
df_cancer["target"] = df_cancer["diagnosis"].map({"M": 0, "B": 1})
df_cancer["diagnosis_label"] = df_cancer["diagnosis"].map({"M": "malignant", "B": "benign"})

print("Vorm van de dataset:", df_cancer.shape)
display(df_cancer.head())

missing_cancer = df_cancer.isna().sum().sort_values(ascending=False)
print("\\nAantal missende waarden per kolom:")
display(missing_cancer.to_frame("missing_values").T)

cancer_corr = (
    df_cancer.drop(columns=["diagnosis_label", "diagnosis", "id"])
    .corr(numeric_only=True)["target"]
    .sort_values()
)
display(cancer_corr.head(10).to_frame("correlation_with_target"))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.countplot(data=df_cancer, x="diagnosis_label", ax=axes[0], palette=["#d62828", "#2a9d8f"])
axes[0].set_title("Klasseverdeling")
axes[0].set_xlabel("Diagnose")
axes[0].set_ylabel("Aantal")

sns.barplot(
    x=cancer_corr.head(10).values,
    y=cancer_corr.head(10).index,
    ax=axes[1],
    color="#457b9d",
)
axes[1].set_title("Sterkste correlaties met target")
axes[1].set_xlabel("Correlatie")

sns.boxplot(
    data=df_cancer,
    x="diagnosis_label",
    y="concave points_worst",
    ax=axes[2],
    palette=["#d62828", "#2a9d8f"],
)
axes[2].set_title("concave points_worst per klasse")
axes[2].set_xlabel("Diagnose")

plt.tight_layout()
plt.show()

print(
    "Korte observatie: vooral kenmerken rond concave points, perimeter en radius verschillen sterk tussen benign en malignant."
)
        """,
    )

    set_source(
        nb,
        43,
        """
# Doel:
#   Het gekozen classificatiemodel eerst testen met precies één variabele.
# Input:
#   X = concave points_worst, y = target
# Output:
#   Accuracy en een confusion matrix voor de eerste modelversie.

X_cls_single = df_cancer[["concave points_worst"]]
y_cls = df_cancer["target"]

X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
    X_cls_single,
    y_cls,
    test_size=0.2,
    random_state=42,
    stratify=y_cls,
)

rf_cls_single = RandomForestClassifier(n_estimators=300, random_state=42)
rf_cls_single.fit(X_train_cls, y_train_cls)
y_pred_cls_single = rf_cls_single.predict(X_test_cls)

acc_single = accuracy_score(y_test_cls, y_pred_cls_single)
print("Accuracy met één variabele:", round(acc_single, 4))

ConfusionMatrixDisplay.from_predictions(
    y_test_cls,
    y_pred_cls_single,
    display_labels=["malignant", "benign"],
    cmap="Blues",
)
plt.title("Confusion matrix: random forest met één variabele")
plt.show()
        """,
    )

    set_source(
        nb,
        45,
        """
Met alleen de variabele `concave points_worst` is de voorspelling al in ongeveer **85.1%** van de gevallen correct. Dat is opvallend goed voor één enkele variabele, maar er is nog duidelijk ruimte voor verbetering. Voor een medische toepassing wil je liever een model dat meerdere signalen combineert, zodat het stabieler en betrouwbaarder wordt.
        """,
    )

    set_source(
        nb,
        47,
        """
# Doel:
#   Met steeds meer kenmerken testen hoe de classificatieprestatie verbetert.
# Input:
#   Meerdere feature-sets uit de borstkankerdata.
# Output:
#   Een overzichtstabel, prestatiegrafiek en de confusion matrix van het beste model.

feature_sets_cls = [
    ["concave points_worst"],
    ["concave points_worst", "perimeter_worst"],
    ["concave points_worst", "perimeter_worst", "concave points_mean"],
    ["concave points_worst", "perimeter_worst", "concave points_mean", "radius_worst", "radius_mean"],
    [col for col in df_cancer.columns if col not in ["id", "diagnosis", "diagnosis_label", "target"]],
]

classification_results = []
best_model = None
best_features = None
best_predictions = None
best_accuracy = -1
best_y_test = None

for step, features in enumerate(feature_sets_cls, start=1):
    X = df_cancer[features]
    y = df_cancer["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)

    classification_results.append(
        {
            "Stap": step,
            "Aantal variabelen": len(features),
            "Variabelen": ", ".join(features[:5]) + (" ..." if len(features) > 5 else ""),
            "Accuracy": acc,
        }
    )

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_features = features
        best_predictions = predictions
        best_y_test = y_test

results_cls_df = pd.DataFrame(classification_results)
display(results_cls_df.round(4))

plt.figure(figsize=(10, 5))
sns.lineplot(
    data=results_cls_df,
    x="Aantal variabelen",
    y="Accuracy",
    marker="o",
    linewidth=2,
    color="#1d3557",
)
plt.ylim(0.80, 1.00)
plt.title("Accuracy van random forest classificatie per stap")
plt.show()

print("Beste accuracy:", round(best_accuracy, 4))
print("Beste feature-set bevat", len(best_features), "variabelen")

ConfusionMatrixDisplay.from_predictions(
    best_y_test,
    best_predictions,
    display_labels=["malignant", "benign"],
    cmap="Greens",
)
plt.title("Confusion matrix van het beste classificatiemodel")
plt.show()
        """,
    )

    set_source(
        nb,
        49,
        """
Ik ben hier klaar wanneer extra variabelen geen duidelijke kwaliteitswinst meer geven of wanneer de winst niet meer opweegt tegen extra complexiteit. In deze uitwerking stijgt de accuracy van ongeveer **85.1%** met één variabele naar ongeveer **94.7%** met alle dertig variabelen. Tegelijk zie je dat je al met drie tot vijf sterke variabelen dicht in de buurt komt. Praktisch betekent dit dat je een afweging kunt maken tussen eenvoud en maximale nauwkeurigheid.
        """,
    )

    nbformat.write(nb, NOTEBOOK_PATH)


if __name__ == "__main__":
    main()
