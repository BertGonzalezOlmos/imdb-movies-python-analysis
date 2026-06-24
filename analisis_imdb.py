# ============================================================
# IMDb Movies Analysis (1980–2026)
# Autor: Bertgil Gree González Olmos
# Descripción:
# Análisis exploratorio de películas IMDb con rankings, evolución temporal,
# análisis por género, popularidad y modelo de regresión para predecir rating.
# ============================================================

# =========================
# 1. IMPORTAR LIBRERÍAS
# =========================
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MultiLabelBinarizer

# =========================
# 2. CONFIGURAR RUTAS
# =========================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "imdb_top_movies_1980_2026.csv"
IMAGES_DIR = BASE_DIR / "images"
IMAGES_DIR.mkdir(exist_ok=True)

# =========================
# 3. CARGAR DATOS
# =========================
df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("VISTA GENERAL DEL DATASET")
print("=" * 70)
print(df.head())
print("\nDimensiones:", df.shape)
print("\nColumnas:")
print(df.columns.tolist())

# =========================
# 4. LIMPIEZA Y REVISIÓN
# =========================
print("\n" + "=" * 70)
print("INFO DEL DATASET")
print("=" * 70)
print(df.info())

print("\nValores nulos por columna:")
print(df.isnull().sum())

print("\nDuplicados:", df.duplicated().sum())

# Eliminar duplicados si existieran
df = df.drop_duplicates()

# Convertir tipos por seguridad
df["year"] = pd.to_numeric(df["year"], errors="coerce")
df["runtime_minutes"] = pd.to_numeric(df["runtime_minutes"], errors="coerce")
df["average_rating"] = pd.to_numeric(df["average_rating"], errors="coerce")
df["num_votes"] = pd.to_numeric(df["num_votes"], errors="coerce")

# Eliminar filas con nulos en variables clave
df = df.dropna(subset=["year", "runtime_minutes", "average_rating", "num_votes", "genres"])

print("\nDimensiones después de limpieza:", df.shape)

# =========================
# 5. ESTADÍSTICA DESCRIPTIVA
# =========================
print("\n" + "=" * 70)
print("ESTADÍSTICA DESCRIPTIVA")
print("=" * 70)
print(df[["year", "runtime_minutes", "average_rating", "num_votes"]].describe())

# =========================
# 6. TOP PELÍCULAS MEJOR CALIFICADAS
# =========================
print("\n" + "=" * 70)
print("TOP 10 PELÍCULAS POR AVERAGE RATING")
print("=" * 70)

top_rating = (
    df.sort_values(["average_rating", "num_votes"], ascending=[False, False])
      [["title", "year", "average_rating", "num_votes"]]
      .head(10)
)
print(top_rating)

# -------------------------
# Ranking ponderado (rating + votos)
# Fórmula estilo IMDb:
# WR = (v/(v+m))*R + (m/(v+m))*C
# R = average_rating
# v = num_votes
# m = umbral mínimo de votos (percentil 90)
# C = promedio global de rating
# -------------------------
C = df["average_rating"].mean()
m = df["num_votes"].quantile(0.90)

df["weighted_rating"] = (
    (df["num_votes"] / (df["num_votes"] + m)) * df["average_rating"] +
    (m / (df["num_votes"] + m)) * C
)

print("\n" + "=" * 70)
print("TOP 10 PELÍCULAS POR RANKING PONDERADO")
print("=" * 70)

top_weighted = (
    df.sort_values("weighted_rating", ascending=False)
      [["title", "year", "average_rating", "num_votes", "weighted_rating"]]
      .head(10)
)
print(top_weighted)

# =========================
# 7. EVOLUCIÓN POR AÑO
# =========================
movies_per_year = df.groupby("year").size().reset_index(name="movie_count")
rating_per_year = df.groupby("year")["average_rating"].mean().reset_index(name="avg_rating")

best_years = (
    df.groupby("year")["average_rating"]
      .mean()
      .sort_values(ascending=False)
      .head(10)
      .reset_index()
)

print("\n" + "=" * 70)
print("TOP 10 AÑOS CON MEJOR RATING PROMEDIO")
print("=" * 70)
print(best_years)

# Gráfico: cantidad de películas por año
plt.figure(figsize=(12,5))
plt.plot(movies_per_year["year"], movies_per_year["movie_count"])
plt.title("Cantidad de películas por año")
plt.xlabel("Año")
plt.ylabel("Número de películas")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(IMAGES_DIR / "movies_per_year.png")
plt.show()

# Gráfico: rating promedio por año
plt.figure(figsize=(12,5))
plt.plot(rating_per_year["year"], rating_per_year["avg_rating"])
plt.title("Rating promedio por año")
plt.xlabel("Año")
plt.ylabel("Average rating")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(IMAGES_DIR / "rating_per_year.png")
plt.show()

# =========================
# 8. ANÁLISIS POR GÉNERO
# =========================
# Separar géneros
df["genre_list"] = df["genres"].str.split(", ")
genre_df = df.explode("genre_list")

genre_count = (
    genre_df.groupby("genre_list")
            .size()
            .reset_index(name="movie_count")
            .sort_values("movie_count", ascending=False)
)

genre_rating = (
    genre_df.groupby("genre_list")["average_rating"]
            .mean()
            .reset_index(name="avg_rating")
            .sort_values("avg_rating", ascending=False)
)

genre_votes = (
    genre_df.groupby("genre_list")["num_votes"]
            .sum()
            .reset_index(name="total_votes")
            .sort_values("total_votes", ascending=False)
)

print("\n" + "=" * 70)
print("GÉNEROS MÁS FRECUENTES")
print("=" * 70)
print(genre_count.head(10))

print("\n" + "=" * 70)
print("GÉNEROS CON MEJOR RATING PROMEDIO")
print("=" * 70)
print(genre_rating.head(10))

print("\n" + "=" * 70)
print("GÉNEROS CON MÁS VOTOS")
print("=" * 70)
print(genre_votes.head(10))

# Gráfico: géneros más frecuentes
plt.figure(figsize=(10,6))
top_genres = genre_count.head(10).sort_values("movie_count")
plt.barh(top_genres["genre_list"], top_genres["movie_count"])
plt.title("Top 10 géneros más frecuentes")
plt.xlabel("Cantidad de películas")
plt.tight_layout()
plt.savefig(IMAGES_DIR / "top_genres_count.png")
plt.show()

# Gráfico: géneros con mejor rating
plt.figure(figsize=(10,6))
top_genres_rating = genre_rating.head(10).sort_values("avg_rating")
plt.barh(top_genres_rating["genre_list"], top_genres_rating["avg_rating"])
plt.title("Top 10 géneros con mejor rating promedio")
plt.xlabel("Average rating")
plt.tight_layout()
plt.savefig(IMAGES_DIR / "top_genres_rating.png")
plt.show()

# =========================
# 9. DURACIÓN DE PELÍCULAS
# =========================
print("\n" + "=" * 70)
print("ANÁLISIS DE DURACIÓN")
print("=" * 70)

print("Duración promedio:", round(df["runtime_minutes"].mean(), 2), "min")

longest_movies = (
    df.sort_values("runtime_minutes", ascending=False)
      [["title", "year", "runtime_minutes", "average_rating"]]
      .head(10)
)
shortest_movies = (
    df.sort_values("runtime_minutes", ascending=True)
      [["title", "year", "runtime_minutes", "average_rating"]]
      .head(10)
)

print("\nPelículas más largas:")
print(longest_movies)

print("\nPelículas más cortas:")
print(shortest_movies)

# Relación duración vs rating
plt.figure(figsize=(8,5))
plt.scatter(df["runtime_minutes"], df["average_rating"], alpha=0.35)
plt.title("Relación entre duración y rating")
plt.xlabel("Duración (minutos)")
plt.ylabel("Average rating")
plt.tight_layout()
plt.savefig(IMAGES_DIR / "runtime_vs_rating.png")
plt.show()

# =========================
# 10. POPULARIDAD
# =========================
print("\n" + "=" * 70)
print("POPULARIDAD")
print("=" * 70)

most_voted = (
    df.sort_values("num_votes", ascending=False)
      [["title", "year", "average_rating", "num_votes"]]
      .head(10)
)
print("Top 10 películas con más votos:")
print(most_voted)

# Relación votos vs rating
plt.figure(figsize=(8,5))
plt.scatter(df["num_votes"], df["average_rating"], alpha=0.35)
plt.title("Relación entre número de votos y rating")
plt.xlabel("Número de votos")
plt.ylabel("Average rating")
plt.tight_layout()
plt.savefig(IMAGES_DIR / "votes_vs_rating.png")
plt.show()

# Opcional: usar log para visualizar mejor votos
plt.figure(figsize=(8,5))
plt.scatter(np.log1p(df["num_votes"]), df["average_rating"], alpha=0.35)
plt.title("Relación entre log(votos) y rating")
plt.xlabel("log(1 + num_votes)")
plt.ylabel("Average rating")
plt.tight_layout()
plt.savefig(IMAGES_DIR / "log_votes_vs_rating.png")
plt.show()

# =========================
# 11. MODELO DE REGRESIÓN
# Objetivo: predecir average_rating
# Variables:
# - year
# - runtime_minutes
# - num_votes
# - genres
# =========================
print("\n" + "=" * 70)
print("MODELO DE REGRESIÓN")
print("=" * 70)

# Codificar géneros (multi-label)
mlb = MultiLabelBinarizer()
genre_encoded = pd.DataFrame(
    mlb.fit_transform(df["genre_list"]),
    columns=mlb.classes_,
    index=df.index
)

# Construir X e y
X = pd.concat([
    df[["year", "runtime_minutes", "num_votes"]],
    genre_encoded
], axis=1)

y = df["average_rating"]

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Modelo
model = LinearRegression()
model.fit(X_train, y_train)

# Predicciones
y_pred = model.predict(X_test)

# Métricas
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"MAE : {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²  : {r2:.4f}")

# Coeficientes del modelo
coef_df = pd.DataFrame({
    "variable": X.columns,
    "coefficient": model.coef_
}).sort_values("coefficient", ascending=False)

print("\nVariables con mayor impacto positivo en el rating:")
print(coef_df.head(10))

print("\nVariables con mayor impacto negativo en el rating:")
print(coef_df.tail(10))

# Gráfico reales vs predichos
plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred, alpha=0.35)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)
plt.title("Regresión: ratings reales vs predichos")
plt.xlabel("Rating real")
plt.ylabel("Rating predicho")
plt.tight_layout()
plt.savefig(IMAGES_DIR / "real_vs_predicted_rating.png")
plt.show()

# =========================
# 12. CONCLUSIONES AUTOMÁTICAS
# =========================
print("\n" + "=" * 70)
print("CONCLUSIONES DEL ANÁLISIS")
print("=" * 70)

best_year = rating_per_year.sort_values("avg_rating", ascending=False).iloc[0]
print(f"1) El año con mejor rating promedio es {int(best_year['year'])} con {best_year['avg_rating']:.2f}.")

top_genre = genre_rating.iloc[0]
print(f"2) El género con mejor rating promedio es {top_genre['genre_list']} con {top_genre['avg_rating']:.2f}.")

most_popular_movie = most_voted.iloc[0]
print(
    f"3) La película con más votos es '{most_popular_movie['title']}' "
    f"({int(most_popular_movie['year'])}) con {int(most_popular_movie['num_votes']):,} votos."
)

print(
    f"4) El modelo de regresión obtuvo un R² de {r2:.4f}, "
    f"lo que indica cuánto del rating puede explicarse por año, duración, votos y géneros."
)

print("\nAnálisis finalizado. Revisa la carpeta 'images' para ver los gráficos guardados.")

# ============================================================
# 13. GUARDAR RESULTADOS DEL ANÁLISIS
# ============================================================

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# -------------------------
# 13.1 Guardar tablas en CSV
# -------------------------
top_rating.to_csv(RESULTS_DIR / "top_rating_movies.csv", index=False)
top_weighted.to_csv(RESULTS_DIR / "top_weighted_movies.csv", index=False)
best_years.to_csv(RESULTS_DIR / "best_years.csv", index=False)
genre_count.to_csv(RESULTS_DIR / "genre_count.csv", index=False)
genre_rating.to_csv(RESULTS_DIR / "genre_rating.csv", index=False)
genre_votes.to_csv(RESULTS_DIR / "genre_votes.csv", index=False)
most_voted.to_csv(RESULTS_DIR / "most_voted_movies.csv", index=False)

# -------------------------
# 13.2 Guardar métricas del modelo
# -------------------------
model_metrics = pd.DataFrame({
    "metric": ["MAE", "RMSE", "R2"],
    "value": [mae, rmse, r2]
})

model_metrics.to_csv(RESULTS_DIR / "model_metrics.csv", index=False)

# -------------------------
# 13.3 Guardar coeficientes del modelo
# -------------------------
coef_df.to_csv(RESULTS_DIR / "model_coefficients.csv", index=False)

# -------------------------
# 13.4 Guardar todo en un Excel con varias hojas
# -------------------------
excel_output = RESULTS_DIR / "imdb_analysis_results.xlsx"

with pd.ExcelWriter(excel_output, engine="openpyxl") as writer:
    top_rating.to_excel(writer, sheet_name="Top Rating", index=False)
    top_weighted.to_excel(writer, sheet_name="Top Weighted", index=False)
    best_years.to_excel(writer, sheet_name="Best Years", index=False)
    genre_count.to_excel(writer, sheet_name="Genre Count", index=False)
    genre_rating.to_excel(writer, sheet_name="Genre Rating", index=False)
    genre_votes.to_excel(writer, sheet_name="Genre Votes", index=False)
    most_voted.to_excel(writer, sheet_name="Most Voted", index=False)
    model_metrics.to_excel(writer, sheet_name="Model Metrics", index=False)
    coef_df.to_excel(writer, sheet_name="Model Coefficients", index=False)

print("\n" + "=" * 70)
print("RESULTADOS GUARDADOS CORRECTAMENTE")
print("=" * 70)
print(f"Carpeta de resultados: {RESULTS_DIR}")
print(f"Excel final: {excel_output}")