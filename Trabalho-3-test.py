import pandas as pd 
import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.under_sampling import RandomUnderSampler
from collections import Counter
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from pyswarms.single.global_best import GlobalBestPSO   # PSO
from sklearn.model_selection import cross_val_score

# Carregar os dados
dados = pd.read_csv(r'C:\Users\guilh\OneDrive\Área de Trabalho\Trabalho-Machine-Learning\Steel_industry_data.csv')

# Definir features e rótulos
feature_names = [
    "Usage_kWh",
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2(tCO2)",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM"
]
X = dados[feature_names].values
y = dados["Load_Type"].values

# Padronização dos dados
X_scaled = StandardScaler().fit_transform(X)

# Balanceamento (undersampling)
rus = RandomUnderSampler(random_state=42)
X_res, y_res = rus.fit_resample(X_scaled, y)

print("Distribuição antes do balanceamento:", Counter(y))
print("Distribuição depois do balanceamento:", Counter(y_res))


# 1) HOLDOUT — Divisão em treino e teste
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.20, random_state=42, stratify=y_res
)


# Funções para aplicar K-Fold dentro dos métodos

def avaliar_decision_tree_kfold(X_train, y_train):
    modelo = DecisionTreeClassifier(random_state=42)
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(modelo, X_train, y_train, cv=kfold, scoring='accuracy')
    print("\n=== Decision Tree ===")
    print("Acurácia por fold:", scores)
    print("Acurácia média:", scores.mean())
    return modelo  # retorna o modelo não treinado ainda

def avaliar_random_forest_kfold(X_train, y_train):
    modelo = RandomForestClassifier(random_state=42)
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(modelo, X_train, y_train, cv=kfold, scoring='accuracy')
    print("\n=== Random Forest ===")
    print("Acurácia por fold:", scores)
    print("Acurácia média:", scores.mean())
    return modelo  # retorna o modelo não treinado ainda


# -----------------------------------------------------------
#  PSO – OTIMIZAÇÃO DE HIPERPARÂMETROS
# -----------------------------------------------------------

# Função objetivo para Árvores de Decisão
def pso_objetivo_dt(params):
    params = params.astype(int)
    scores = []
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for max_depth, min_samples_split in params:
        modelo = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42
        )
        score = cross_val_score(modelo, X_train, y_train, cv=kfold, scoring='accuracy').mean()
        scores.append(-score)  # PSO minimiza → colocamos negativo
    return np.array(scores)


# Faixas dos hiperparâmetros da Decision Tree
bounds_dt = (np.array([2, 2]), np.array([20, 20]))  # (min_depth, min_split) → (max_depth, max_split)

optimizer_dt = GlobalBestPSO(
    n_particles=10, 
    dimensions=2, 
    options={'c1': 1.5, 'c2': 1.5, 'w': 0.7},
    bounds=bounds_dt
)

best_cost_dt, best_pos_dt = optimizer_dt.optimize(pso_objetivo_dt, iters=20)

best_depth = int(best_pos_dt[0])
best_split = int(best_pos_dt[1])

print("\n=== MELHORES HIPERPARÂMETROS – Decision Tree (PSO) ===")
print("max_depth:", best_depth)
print("min_samples_split:", best_split)



# -------------------- RANDOM FOREST --------------------

def pso_objetivo_rf(params):
    params = params.astype(int)
    scores = []
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for n_estimators, max_depth in params:
        modelo = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42
        )
        score = cross_val_score(modelo, X_train, y_train, cv=kfold, scoring='accuracy').mean()
        scores.append(-score)
    return np.array(scores)

# limites: n_estimators 10 a 200, max_depth 2 a 20
bounds_rf = (np.array([10, 2]), np.array([200, 20]))

optimizer_rf = GlobalBestPSO(
    n_particles=10,
    dimensions=2,
    options={'c1': 1.5, 'c2': 1.5, 'w': 0.7},
    bounds=bounds_rf
)

best_cost_rf, best_pos_rf = optimizer_rf.optimize(pso_objetivo_rf, iters=20)

best_n_estimators = int(best_pos_rf[0])
best_max_depth = int(best_pos_rf[1])

print("\n=== MELHORES HIPERPARÂMETROS – Random Forest (PSO) ===")
print("n_estimators:", best_n_estimators)
print("max_depth:", best_max_depth)


# -----------------------------------------------------------
# TREINAR OS MODELOS OTIMIZADOS (HOLDOUT)
# -----------------------------------------------------------
modelo_dt = DecisionTreeClassifier(
    max_depth=best_depth,
    min_samples_split=best_split,
    random_state=42
).fit(X_train, y_train)

modelo_rf = RandomForestClassifier(
    n_estimators=best_n_estimators,
    max_depth=best_max_depth,
    random_state=42
).fit(X_train, y_train)


# -----------------------------------------------------------
# AVALIAÇÃO FINAL
# -----------------------------------------------------------
print("\n=== Avaliação FINAL - Decision Tree (OTIMIZADA PSO) ===")
y_pred_dt = modelo_dt.predict(X_test)
print("Acurácia:", accuracy_score(y_test, y_pred_dt))
print("F1-Score:", f1_score(y_test, y_pred_dt, average='weighted'))

print("\n=== Avaliação FINAL - Random Forest (OTIMIZADA PSO) ===")
y_pred_rf = modelo_rf.predict(X_test)
print("Acurácia:", accuracy_score(y_test, y_pred_rf))
print("F1-Score:", f1_score(y_test, y_pred_rf, average='weighted'))