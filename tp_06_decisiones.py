"""
tp_06_decisiones.py        (CRISP-DM, fase 5: EVALUACION; decisiones del modelo, canal CARA o CUERPO)
Muestra QUE decide cada modelo, no solo cuanto puntua: matriz de confusion, tipos de error y el enfoque de apoyo al anotador.

  1. MATRIZ DE CONFUSION de RF, MiniRocket y Transformer (una por modelo y canal), sumando los 16 grupos de prueba.
     Sin elegir un umbral con una metrica (eso queda para cuando se agreguen mas metricas): en cada grupo, cada modelo marca como
     mimetismo los casos de mayor puntaje, tantos como la prevalencia de los OTROS 15 grupos (D-30). Asi los tres modelos marcan el mismo
     numero de casos y se comparan en igualdad de condiciones, y el grupo evaluado no influye en su propio corte
     (Kapoor y Narayanan, 2023). Con este corte, la precision y la sensibilidad quedan cercanas entre si.
  2. ERRORES (del Transformer, que es el modelo final; los otros dos se resumen en la matriz): por grupo, por pareja, por tipo de
     mimetismo (sincrono / asincrono), por duracion del episodio, cercania de las falsas alarmas a un episodio real y cobertura.
  3. APOYO AL ANOTADOR (de momento; el objetivo final es detectar sin revision): si la persona que anota revisara solo el X % de los
     segmentos de cada video con mayor puntaje, ¿que porcentaje de los segmentos con mimetismo encontraria? Comparado con revisar
     al azar (X %). Ademas, una linea de tiempo de una sesion con el puntaje por segmento y el mimetismo real.
     El puntaje de un segmento es el MAXIMO de sus 6 parejas; el segmento tiene mimetismo si alguna pareja lo tiene.
     Las lineas de tiempo son del VIDEO COMPLETO de las dos sesiones (A y B) de un grupo (por defecto el 09, --grupo).

Uso (desde la carpeta scripts_tp):
    python tp_06_decisiones.py --canal cara
    python tp_06_decisiones.py --canal cuerpo
    python tp_06_decisiones.py --canal cara --grupo 02            (lineas de tiempo de las sesiones A y B de otro grupo)
Entradas: salidas_tp/modelos_cara/*.parquet y tp_cara_03_casos.parquet (o las equivalentes de cuerpo)
Salidas:  tp_06_<canal>_matriz.csv, tp_06_<canal>_matriz.png, tp_06_<canal>_errores.csv, tp_06_<canal>_apoyo.png,
          tp_06_<canal>_linea_tiempo_<grupo>A.png y ..B.png, tp_06_<canal>_decisiones.txt
Requiere: numpy, pandas, matplotlib
"""
import argparse, glob, os, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(description="Decisiones del modelo: matriz de confusion, errores y apoyo al anotador")
ap.add_argument("--canal", choices=["cara", "cuerpo"], required=True)
ap.add_argument("--salida", default=None, help="carpeta de salida (por defecto salidas_tp para cara y salidas_tp_cuerpo para cuerpo)")
ap.add_argument("--rep", default="seleccion", help="representacion evaluada (por defecto la seleccion de puntos)")
ap.add_argument("--modelos", nargs="+", default=["rf", "minirocket", "transformer"])
ap.add_argument("--final", default="transformer", help="modelo del analisis de errores y de la linea de tiempo")
ap.add_argument("--grupo", default="09", help="grupo cuyas sesiones A y B se dibujan completas en la linea de tiempo (por defecto 09)")
ap.add_argument("--marcar", type=float, default=None, help="fraccion de casos que cada modelo marca como mimetismo (por defecto, la prevalencia de los otros grupos)")
ap.add_argument("--fraccion", type=float, default=0.10, help="fraccion de segmentos que revisaria el anotador en la tabla (por defecto 10 %%)")
a = ap.parse_args()
SAL = a.salida or ("salidas_tp" if a.canal == "cara" else "salidas_tp_cuerpo")
NOM = {"rf": "Random Forest", "minirocket": "MiniRocket", "transformer": "Transformer"}
lineas = []
def p(*x):
    s = " ".join(str(i) for i in x); print(s); lineas.append(s)

# ------------------------------------------------------------------------------------------------ carga
PAT = re.compile(r"^(.+?)__(.+?)__s(\d+)__g(\d+)\.parquet$")
carpeta = os.path.join(SAL, f"modelos_{a.canal}")
rutas = sorted(glob.glob(os.path.join(carpeta, "*.parquet")))
if not rutas:
    raise SystemExit(f"No hay puntajes en {carpeta}. Ejecuta primero el script 04.")
acum = {}                      # (modelo, grupo) -> lista de DataFrames (una por semilla)
for r in rutas:
    m = PAT.match(os.path.basename(r))
    if m and m.group(1) in a.modelos and m.group(2) == a.rep:
        acum.setdefault((m.group(1), m.group(4)), []).append(pd.read_parquet(r))
faltan = [m for m in a.modelos if not any(k[0] == m for k in acum)]
if faltan:
    raise SystemExit(f"Faltan puntajes de {faltan} con la representacion '{a.rep}' en {carpeta}.")
GRUPOS = sorted(set.intersection(*[{k[1] for k in acum if k[0] == m} for m in a.modelos]))
D = {}                         # modelo -> DataFrame con todos los grupos y el puntaje promediado entre semillas
for m in a.modelos:
    trozos = []
    for g in GRUPOS:
        dfs = acum[(m, g)]
        base = dfs[0][["sesion", "seg", "pareja", "y"]].copy()
        for d in dfs[1:]:
            assert base.equals(d[["sesion", "seg", "pareja", "y"]]), f"los casos de {m} grupo {g} cambian entre semillas"
        base["score"] = np.mean([d["score"].to_numpy(float) for d in dfs], axis=0)
        base["grupo"] = g
        trozos.append(base)
    D[m] = pd.concat(trozos, ignore_index=True)
ref = D[a.modelos[0]][["sesion", "seg", "pareja", "y", "grupo"]]
for m in a.modelos[1:]:
    assert ref.equals(D[m][["sesion", "seg", "pareja", "y", "grupo"]]), f"los casos de {m} no coinciden con los de {a.modelos[0]}"
ruta_casos = os.path.join(SAL, f"tp_{a.canal}_03_casos.parquet")
EXTRA = None
if os.path.exists(ruta_casos):
    EXTRA = pd.read_parquet(ruta_casos)[["sesion", "seg", "pareja", "y_sync", "y_async", "usable"]]
p(f"Canal: {a.canal} | representacion: {a.rep} | grupos de prueba: {len(GRUPOS)} ({' '.join(GRUPOS)}) | casos: {len(ref)} | positivos: {int(ref['y'].sum())} ({ref['y'].mean():.2%})")

# ------------------------------------------------------------------------------------------------ 1. matriz de confusion
def conteos(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    return tp, fp, fn, tn

p("\n" + "=" * 90); p("1. MATRIZ DE CONFUSION (cada modelo marca los casos de mayor puntaje, tantos como la prevalencia de los otros grupos; suma de los grupos de prueba)"); p("=" * 90)
PRED = {}; UMBRAL = {}
filas = []
for m in a.modelos:
    d = D[m]; y = d["y"].to_numpy(int); s = d["score"].to_numpy(float); gr = d["grupo"].to_numpy()
    pred = np.zeros(len(d), int); umb = {}
    for g in GRUPOS:
        fuera = gr != g; dentro = gr == g
        frac = a.marcar if a.marcar is not None else float(y[fuera].mean())      # prevalencia de los otros grupos (no usa las etiquetas del grupo evaluado)
        k = max(int(round(frac * dentro.sum())), 1)
        orden = np.argsort(-s[dentro], kind="mergesort"); marca = np.zeros(dentro.sum(), int); marca[orden[:k]] = 1
        pred[dentro] = marca; umb[g] = frac
    PRED[m] = pred; UMBRAL[m] = umb
    tp, fp, fn, tn = conteos(y, pred)
    sens = tp / max(tp + fn, 1); espec = tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1)
    filas.append(dict(modelo=NOM.get(m, m), VP=tp, FP=fp, FN=fn, VN=tn, sensibilidad=sens, especificidad=espec, precision=prec,
                      marcados_pct=(tp + fp) / len(y), prevalencia=y.mean()))
M = pd.DataFrame(filas)
p(M.assign(**{c: M[c].map(lambda v: f"{v:.3f}") for c in ["sensibilidad", "especificidad", "precision", "marcados_pct", "prevalencia"]}).to_string(index=False))
p("\nCada modelo marca, en cada grupo, la misma cantidad de casos: los de mayor puntaje, en numero igual a la prevalencia de los otros 15 grupos."
  "\nLectura: VP = mimetismos detectados; FN = mimetismos que el modelo no vio; FP = falsas alarmas; VN = casos sin mimetismo bien descartados."
  "\n  sensibilidad = VP/(VP+FN) | especificidad = VN/(VN+FP) | precision = VP/(VP+FP) | marcados_pct = fraccion de casos que el modelo marca como mimetismo."
  "\n  Como cada modelo marca casi tantos casos como mimetismos esperados, las falsas alarmas y los mimetismos no vistos son cercanos y la precision queda cerca de la sensibilidad: es una propiedad de este corte.")
M.round(4).to_csv(os.path.join(SAL, f"tp_06_{a.canal}_matriz.csv"), index=False)

fig, ejes = plt.subplots(1, len(a.modelos), figsize=(4.4 * len(a.modelos), 4.3))
ejes = np.atleast_1d(ejes)
for ax, (_, r) in zip(ejes, M.iterrows()):
    mat = np.array([[r["VN"], r["FP"]], [r["FN"], r["VP"]]], float)
    fila = mat / mat.sum(axis=1, keepdims=True)                 # el color muestra el % dentro de cada fila real
    ax.imshow(fila, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(mat[i, j]):,}".replace(",", ".") + f"\n({fila[i, j]:.1%})", ha="center", va="center",
                    color="white" if fila[i, j] > 0.55 else "black", fontsize=11)
    ax.set_xticks([0, 1], ["Sin mimetismo", "Con mimetismo"]); ax.set_yticks([0, 1], ["Sin mimetismo", "Con mimetismo"])
    ax.set_xlabel("Decisión del modelo"); ax.set_ylabel("Anotación humana"); ax.set_title(r["modelo"])
fig.suptitle(f"Matriz de confusión, canal {a.canal} ({len(GRUPOS)} grupos de prueba; entre paréntesis, % de cada fila real)")
fig.tight_layout(); fig.savefig(os.path.join(SAL, f"tp_06_{a.canal}_matriz.png"), dpi=160); plt.close(fig)

# ------------------------------------------------------------------------------------------------ 2. errores (modelo final)
p("\n" + "=" * 90); p(f"2. ERRORES DE {NOM.get(a.final, a.final).upper()} (mismos casos marcados que en la matriz)"); p("=" * 90)
d = D[a.final].copy(); d["pred"] = PRED[a.final]
if EXTRA is not None:
    d = d.merge(EXTRA, on=["sesion", "seg", "pareja"], how="left")
d["VP"] = ((d["y"] == 1) & (d["pred"] == 1)).astype(int); d["FP"] = ((d["y"] == 0) & (d["pred"] == 1)).astype(int)
d["FN"] = ((d["y"] == 1) & (d["pred"] == 0)).astype(int); d["VN"] = ((d["y"] == 0) & (d["pred"] == 0)).astype(int)

def tabla(clave, titulo):
    t = d.groupby(clave, dropna=False)[["VP", "FP", "FN", "VN"]].sum()
    t["positivos"] = t["VP"] + t["FN"]; t["sensibilidad"] = (t["VP"] / t["positivos"].where(t["positivos"] > 0)).round(3)
    t["precision"] = (t["VP"] / (t["VP"] + t["FP"]).where((t["VP"] + t["FP"]) > 0)).round(3)
    t["falsas_alarmas_por_1000"] = (1000 * t["FP"] / (t["FP"] + t["VN"])).round(1)
    p(f"\n{titulo}"); p(t.to_string())
    t.insert(0, "analisis", titulo)
    return t.reset_index().rename(columns={clave: "categoria"}) if isinstance(clave, str) else t.reset_index()

SALIDA_ERR = []
SALIDA_ERR.append(tabla("grupo", "2a. Por grupo de prueba"))
SALIDA_ERR.append(tabla("pareja", "2b. Por pareja de participantes"))

if EXTRA is not None:
    pos = d[d["y"] == 1]
    p("\n2c. Por tipo de mimetismo (solo casos positivos; un caso puede tener ambos)")
    filas = []
    for nombre_t, col in (("sincrono", "y_sync"), ("asincrono", "y_async")):
        s_ = pos[pos[col] == 1]
        filas.append(dict(categoria=nombre_t, positivos=len(s_), detectados=int(s_["pred"].sum()), sensibilidad=round(s_["pred"].mean(), 3) if len(s_) else np.nan))
    T = pd.DataFrame(filas); p(T.to_string(index=False)); T.insert(0, "analisis", "2c. Por tipo de mimetismo"); SALIDA_ERR.append(T)
    d["usable"] = d["usable"].fillna(True)
    SALIDA_ERR.append(tabla("usable", "2f. Por cobertura de la malla/pose (usable = cobertura suficiente en las dos personas, D-05)"))

# duracion de episodios: tramos consecutivos de y=1 dentro de cada serie (sesion x pareja)
d = d.sort_values(["sesion", "pareja", "seg"]).reset_index(drop=True)
nuevo = (d["seg"].diff() != 1) | (d["sesion"] != d["sesion"].shift()) | (d["pareja"] != d["pareja"].shift()) | (d["y"] != d["y"].shift())
d["tramo"] = nuevo.cumsum()
ep = d[d["y"] == 1].groupby("tramo").agg(largo=("seg", "size"), detectado=("pred", "max"), fraccion=("pred", "mean"))
ep["duracion"] = pd.cut(ep["largo"], [0, 1, 3, 1000], labels=["1 segmento (2 s)", "2 a 3 segmentos (4 a 6 s)", "4 o mas (8 s o mas)"])
t = ep.groupby("duracion", observed=False).agg(episodios=("largo", "size"), con_algun_aviso=("detectado", "sum"), fraccion_media_detectada=("fraccion", "mean")).round(3)
t["episodios_detectados_pct"] = (100 * t["con_algun_aviso"] / t["episodios"].where(t["episodios"] > 0)).round(1)
p("\n2d. Por duracion del episodio (un episodio = segmentos consecutivos con mimetismo en una pareja; 'detectado' = el modelo avisa en al menos uno)")
p(t.to_string()); t2 = t.reset_index().rename(columns={"duracion": "categoria"}); t2.insert(0, "analisis", "2d. Por duracion del episodio"); SALIDA_ERR.append(t2)

# cercania de las falsas alarmas: ¿estan al lado de un episodio real? (+-1 segmento = 2 s)
cerca = np.zeros(len(d), bool)
yy = d["y"].to_numpy(); misma = ((d["sesion"] == d["sesion"].shift()) & (d["pareja"] == d["pareja"].shift()) & (d["seg"].diff() == 1)).to_numpy()
prev_pos = np.r_[False, yy[:-1] == 1] & misma
sig_pos = np.r_[yy[1:] == 1, False] & np.r_[misma[1:], False]
cerca = prev_pos | sig_pos
fp_ = d["FP"].to_numpy() == 1
n_fp = int(fp_.sum()); n_cerca = int((fp_ & cerca).sum())
p(f"\n2e. Falsas alarmas: {n_fp} en total; {n_cerca} ({n_cerca / max(n_fp, 1):.1%}) ocurren a 2 s o menos de un segmento con mimetismo de la misma pareja "
  "(posible desfase temporal de la anotacion, no un error grueso) y el resto ocurre lejos de cualquier episodio.")
SALIDA_ERR.append(pd.DataFrame([dict(analisis="2e. Falsas alarmas cerca de un episodio", categoria="cerca (<= 2 s)", FP=n_cerca),
                                dict(analisis="2e. Falsas alarmas cerca de un episodio", categoria="lejos", FP=n_fp - n_cerca)]))
pd.concat(SALIDA_ERR, ignore_index=True).to_csv(os.path.join(SAL, f"tp_06_{a.canal}_errores.csv"), index=False)

# ------------------------------------------------------------------------------------------------ 3. apoyo al anotador
p("\n" + "=" * 90); p("3. APOYO AL ANOTADOR (de momento): revisar solo el X % de segmentos de cada video con mayor puntaje"); p("=" * 90)
FRACS = np.linspace(0, 1, 101)
CURVA = {}
SEGDF = {}
for m in a.modelos:
    seg = D[m].groupby(["sesion", "seg"], as_index=False).agg(score=("score", "max"), y=("y", "max"), grupo=("grupo", "first"))
    SEGDF[m] = seg
    hallado = np.zeros(len(FRACS)); total = 0
    for _, g_ in seg.groupby("sesion"):
        s_ = g_["score"].to_numpy(); y_ = g_["y"].to_numpy(); n = len(g_)
        orden = np.argsort(-s_, kind="mergesort"); acumul = np.r_[0, np.cumsum(y_[orden])]
        k = np.round(FRACS * n).astype(int)
        hallado += acumul[k]; total += y_.sum()
    CURVA[m] = hallado / total
npos_seg = int(SEGDF[a.modelos[0]]["y"].sum()); nseg = len(SEGDF[a.modelos[0]])
p(f"Segmentos (se suman las 6 parejas): {nseg} | con mimetismo: {npos_seg} ({npos_seg / nseg:.1%})")
i10 = int(round(a.fraccion * 100))
filas = []
for m in a.modelos:
    filas.append(dict(modelo=NOM.get(m, m), **{f"revisando_{k}pct": f"{CURVA[m][k]:.1%}" for k in (5, 10, 20, 30)}))
filas.append(dict(modelo="Al azar", **{f"revisando_{k}pct": f"{k}%" for k in (5, 10, 20, 30)}))
p("Porcentaje de los segmentos con mimetismo que se encuentran al revisar solo ese % de cada video:")
p(pd.DataFrame(filas).to_string(index=False))
mf = a.final
p(f"\nEjemplo con {NOM.get(mf, mf)}: revisando el {i10} % de los segmentos de cada video (el de mayor puntaje) se encuentra el {CURVA[mf][i10]:.1%} de los "
  f"segmentos con mimetismo; al azar se encontraria el {i10} %. Es una ayuda para priorizar, no un detector que reemplace la revision.")

fig, ax = plt.subplots(figsize=(6.2, 5))
for m in a.modelos:
    ax.plot(100 * FRACS, 100 * CURVA[m], label=NOM.get(m, m), lw=2)
ax.plot([0, 100], [0, 100], "k--", lw=1.2, label="Revisar al azar")
ax.set_xlabel("% de segmentos de cada video que revisa la persona (de mayor a menor puntaje)")
ax.set_ylabel("% de segmentos con mimetismo encontrados"); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
ax.set_title(f"Apoyo al anotador, canal {a.canal}"); ax.legend(loc="lower right"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(SAL, f"tp_06_{a.canal}_apoyo.png"), dpi=160); plt.close(fig)

# lineas de tiempo del video completo de las dos sesiones del grupo elegido
seg = SEGDF[mf]
for ses in (f"{a.grupo}A", f"{a.grupo}B"):
    g_ = seg[seg["sesion"] == ses].sort_values("seg")
    if len(g_) == 0:
        p(f"\nNo hay datos de la sesion {ses} (¿el grupo {a.grupo} es un grupo de prueba?)."); continue
    t_min = g_["seg"].to_numpy() * 2.0 / 60.0
    umbral_top = np.quantile(g_["score"], 1 - a.fraccion)
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.plot(t_min, g_["score"], color="#1f4e79", lw=1.1, label="Puntaje del modelo (máximo de las 6 parejas)")
    pos = g_["y"].to_numpy() == 1
    ancho = 2.0 / 60.0
    for tm in t_min[pos]:
        ax.axvspan(tm, tm + ancho, color="#e07b00", alpha=.45, lw=0)
    ax.axhline(umbral_top, color="#b00020", ls="--", lw=1.2, label=f"Corte del {int(a.fraccion * 100)} % de segmentos con mayor puntaje")
    ax.plot([], [], color="#e07b00", alpha=.6, lw=8, label="Mimetismo anotado por humanos")
    ax.set_xlim(0, t_min.max() + ancho)
    ax.set_xlabel("Minuto del video"); ax.set_ylabel("Puntaje"); ax.set_title(f"Sesión {ses}: ¿en qué minutos es más probable el mimetismo? ({a.canal}, {NOM.get(mf, mf)})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8, frameon=False); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(SAL, f"tp_06_{a.canal}_linea_tiempo_{ses}.png"), dpi=160); plt.close(fig)
    top = g_[g_["score"] >= umbral_top]
    acierto = int(top["y"].sum()); posibles = int(g_["y"].sum())
    p(f"\nLinea de tiempo, sesion {ses} ({len(g_)} segmentos = {len(g_) * 2 / 60:.1f} min, {posibles} con mimetismo): entre los {len(top)} segmentos de mayor puntaje hay {acierto} con mimetismo "
      f"({acierto / max(posibles, 1):.0%} de los mimetismos de la sesion; al azar se esperaria {a.fraccion:.0%}).")
    top5 = g_.sort_values("score", ascending=False).head(5)
    p("Los 5 momentos de mayor puntaje (para que la persona los revise primero):")
    for _, r in top5.iterrows():
        seg_s = int(r["seg"] * 2)
        p(f"  minuto {seg_s // 60}:{seg_s % 60:02d}  puntaje {r['score']:.3f}  ->  {'HAY mimetismo anotado' if r['y'] == 1 else 'sin mimetismo anotado'}")

p("\nLimitaciones: (1) la cantidad de casos marcados es una decision propia (la prevalencia de los otros grupos), no el punto optimo de cada modelo; "
  "(2) la etiqueta es la anotacion de una sola persona; (3) el enfoque de apoyo es transitorio: el objetivo es detectar sin revision; "
  "(4) las lineas de tiempo son de un solo grupo elegido como ejemplo, no un resultado agregado; si se elige el grupo donde mejor funciona el modelo, el ejemplo es optimista.")
os.makedirs(SAL, exist_ok=True)
with open(os.path.join(SAL, f"tp_06_{a.canal}_decisiones.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lineas) + "\n")
print(f"\nListo. Archivos tp_06_{a.canal}_* en {SAL}")
