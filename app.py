import streamlit as st
import requests
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ============================================================
# USD/BRL Forecast v8 — Backtest Automático
# Zero upload. Zero download. Calibração reconstruída.
# ============================================================
st.set_page_config(
    page_title="USD/BRL Forecast",
    page_icon="💵",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# 1) Coleta BCB (cache 1h)
# ============================================================
@st.cache_data(ttl=3600, show_spinner="Buscando PTAX no BCB...")
def fetch_ptax(days_back=3650):
    today = datetime.today()
    start = (today - timedelta(days=days_back)).strftime("%d/%m/%Y")
    end = today.strftime("%d/%m/%Y")
    url = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.1/dados"
    try:
        r = requests.get(url, params={"formato": "json",
                                      "dataInicial": start,
                                      "dataFinal": end}, timeout=30)
        r.raise_for_status()
        d = pd.DataFrame(r.json())
        d["data"]  = pd.to_datetime(d["data"], dayfirst=True)
        d["valor"] = pd.to_numeric(d["valor"], errors="coerce")
        df = d.set_index("data")["valor"].rename("usd").to_frame()
        df["ret"] = np.log(df["usd"]).diff()
        return df.dropna()
    except Exception as e:
        st.error(f"Erro BCB: {e}")
        return pd.DataFrame()

# ============================================================
# 2) Modelo (idêntico ao v7.4)
# ============================================================
def compute_vols(df):
    ret = df["ret"].values
    med = np.median(ret); mad = np.median(np.abs(ret - med))
    sigma_ref = 1.4826 * mad
    ret_A = ret.copy()
    spk = np.abs(ret_A) > 3 * sigma_ref
    med_normal = (float(np.median(np.abs(ret[~spk][-252:])))
                  if (~spk).sum() else sigma_ref)
    ret_A[spk] = np.sign(ret_A[spk]) * med_normal
    vol_A = float(np.std(ret_A[-21:], ddof=1))
    lam = 0.94; v = float(np.var(ret[:252]))
    for x in ret: v = lam * v + (1 - lam) * x * x
    vol_B = float(np.sqrt(v))
    vol_C = float(np.sqrt((vol_A**2 + vol_B**2) / 2))
    return vol_A, vol_B, vol_C, sigma_ref

def compute_regime(df):
    last_20 = df.tail(20).copy()
    last_20["tipo"] = pd.cut(last_20["ret"].abs(),
        bins=[-1, 0.008, 0.018, 0.030, 1],
        labels=["calmo", "normal", "tenso", "extremo"]).astype(str)
    calmos = 0
    for t in last_20["tipo"].iloc[::-1]:
        if t == "calmo": calmos += 1
        else: break
    tensos_5 = int(((last_20["tipo"].iloc[-5:] == "tenso") |
                    (last_20["tipo"].iloc[-5:] == "extremo")).sum())
    ratio = float(np.std(df["ret"].tail(20)) / np.std(df["ret"].tail(252)))
    return last_20, calmos, tensos_5, ratio

def recommend(calmos, tensos_5, vA, vB, vC):
    if calmos >= 3 and tensos_5 == 0:
        return "A", vA, f"{calmos} dias calmos"
    elif tensos_5 >= 2:
        return "B", vB, f"{tensos_5} tensos em 5"
    else:
        return "C", vC, "sem sinal claro"

def project(last_price, last_date, sigma, n=10):
    future = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=n)
    cs = np.sqrt(np.cumsum(np.full(n, sigma)**2))
    p = np.full(n, last_price)
    return pd.DataFrame({
        "Data": future,
        "Ponto": p,
        "Lo68": p*np.exp(-1.00*cs), "Hi68": p*np.exp(+1.00*cs),
        "Lo95": p*np.exp(-1.96*cs), "Hi95": p*np.exp(+1.96*cs),
    })

# ============================================================
# 3) Backtest automático (cache 1h, invalida com novo PTAX)
# ============================================================
def _backtest(df, n_days=60):
    results = []
    end_idx = len(df) - 10
    if end_idx < 252: return pd.DataFrame()
    start_idx = max(252, end_idx - n_days)
    for i in range(start_idx, end_idx):
        hist = df.iloc[:i+1]
        try:
            vA, vB, vC, _ = compute_vols(hist)
            _, c, t5, _ = compute_regime(hist)
            cen, vol_rec, _ = recommend(c, t5, vA, vB, vC)
            lp = float(hist["usd"].iloc[-1])
            ld = hist.index[-1]
            proj = project(lp, ld, vol_rec, n=10)
        except Exception:
            continue
        for h in range(1, 11):
            j = i + h
            if j >= len(df): break
            real = float(df["usd"].iloc[j])
            p = proj.iloc[h-1]
            results.append({
                "run_date":    ld, "target_date": df.index[j],
                "horizon":     h, "scenario": cen,
                "pred":        float(p["Ponto"]),
                "lo68":        float(p["Lo68"]), "hi68": float(p["Hi68"]),
                "lo95":        float(p["Lo95"]), "hi95": float(p["Hi95"]),
                "real":        real,
                "err":         real - float(p["Ponto"]),
                "abs_err":     abs(real - float(p["Ponto"])),
                "in68":        float(p["Lo68"]) <= real <= float(p["Hi68"]),
                "in95":        float(p["Lo95"]) <= real <= float(p["Hi95"]),
            })
    return pd.DataFrame(results)

@st.cache_data(ttl=3600, show_spinner="Rodando backtest de calibração...")
def run_backtest(last_date_str, n_days=60):
    df = fetch_ptax()
    return _backtest(df, n_days)

# ============================================================
# 4) Layout principal
# ============================================================
df = fetch_ptax()
if df.empty:
    st.error("Sem dados do BCB.")
    st.stop()

last_date = df.index[-1]
last_price = float(df["usd"].iloc[-1])
gap = (datetime.today().date() - last_date.date()).days

vA, vB, vC, _ = compute_vols(df)
last_20, calmos, tensos_5, ratio = compute_regime(df)
cen, vol_rec, motivo = recommend(calmos, tensos_5, vA, vB, vC)
proj = project(last_price, last_date, vol_rec)

st.title("💵 USD/BRL Forecast")
st.caption(f"Última PTAX: **R$ {last_price:.4f}** em {last_date.date()} "
           f"(defasagem {gap}d) · Modelo: vol {vol_rec*100:.3f}%/dia")

# ---------- Card principal ----------
d1, d5, d10 = proj.iloc[0], proj.iloc[4], proj.iloc[-1]
c1, c2, c3 = st.columns([1.4, 1, 1])
with c1:
    st.metric(
        label=f"Projeção D+10 · {d10['Data'].strftime('%d/%m')}",
        value=f"R$ {d10['Ponto']:.4f}",
        delta=f"IC95: R$ {d10['Lo95']:.4f} – {d10['Hi95']:.4f}",
        delta_color="off",
    )
with c2:
    st.metric("Cenário", cen, help=motivo)
    st.caption(f"vol {vol_rec*100:.3f}%/dia")
with c3:
    regime_label = ("TENSO" if tensos_5 >= 2
                    else ("CALMO" if calmos >= 3 else "NORMAL"))
    st.metric("Regime", regime_label)
    st.caption(f"σ20/σ252 = {ratio:.2f}")

st.divider()

# ---------- Tabs ----------
t1, t2, t3, t4 = st.tabs(
    ["📈 Projeção", "🎯 Calibração", "🔍 Diagnóstico", "📊 Histórico"])

# ============================================================
# TAB 1 — Projeção
# ============================================================
with t1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=proj["Data"], y=proj["Hi95"], mode="lines",
                             line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=proj["Data"], y=proj["Lo95"], mode="lines",
                             line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(33,150,243,0.15)", name="IC95"))
    fig.add_trace(go.Scatter(x=proj["Data"], y=proj["Hi68"], mode="lines",
                             line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=proj["Data"], y=proj["Lo68"], mode="lines",
                             line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(33,150,243,0.30)", name="IC68"))
    hist = df.tail(90)
    fig.add_trace(go.Scatter(x=hist.index, y=hist["usd"], mode="lines",
                             line=dict(color="black", width=2), name="PTAX 90d"))
    fig.add_trace(go.Scatter(x=proj["Data"], y=proj["Ponto"], mode="lines+markers",
                             line=dict(dash="dash", color="#2196f3"), name="Projeção"))
    fig.add_vline(x=last_date, line_dash="dot", line_color="grey")
    fig.update_layout(height=450, margin=dict(l=0, r=0, t=20, b=0),
                      hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig, use_container_width=True)

    tbl = proj.copy()
    tbl["Data"] = tbl["Data"].dt.strftime("%d/%m/%Y")
    tbl = tbl.rename(columns={"Ponto": "Ponto(R$)", "Lo68": "IC68 inf",
                              "Hi68": "IC68 sup", "Lo95": "IC95 inf",
                              "Hi95": "IC95 sup"})
    st.dataframe(tbl.style.format({
        "Ponto(R$)": "{:.4f}", "IC68 inf": "{:.4f}", "IC68 sup": "{:.4f}",
        "IC95 inf": "{:.4f}", "IC95 sup": "{:.4f}"}),
        use_container_width=True, hide_index=True)

# ============================================================
# TAB 2 — Calibração (backtest automático)
# ============================================================
with t2:
    bt = run_backtest(str(last_date.date()), n_days=60)

    if bt.empty:
        st.warning("Backtest indisponível — histórico insuficiente.")
    else:
        # ---- KPIs ----
        cov95 = bt["in95"].mean()
        cov68 = bt["in68"].mean()
        mae   = bt["abs_err"].mean()
        mae_pct = (bt["abs_err"] / bt["real"]).mean() * 100
        bias  = bt["err"].mean()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Cobertura IC95", f"{cov95*100:.1f}%",
                  help=f"Alvo: 95% · {len(bt)} obs")
        k2.metric("Cobertura IC68", f"{cov68*100:.1f}%",
                  help=f"Alvo: 68% · {len(bt)} obs")
        k3.metric("MAE", f"R$ {mae:.4f}",
                  help=f"{mae_pct:.2f}% do preço")
        k4.metric("Viés", f"{bias*100:+.3f}%",
                  help="real − previsto; >0 = subestima queda")

        # ---- Veredicto ----
        if cov95 >= 0.90:
            st.success(f"✅ Modelo **calibrado**. Cobertura IC95 = {cov95*100:.1f}% "
                       f"(alvo 95%). As bandas refletem o risco real.")
        elif cov95 >= 0.80:
            st.warning(f"⚠️ Modelo **ligeiramente otimista**. Cobertura IC95 = "
                       f"{cov95*100:.1f}% < 95%. Considere alargar a banda "
                       f"em ~{(0.95-cov95)*100:.0f}pp.")
        else:
            st.error(f"🚨 Modelo **otimista**. Cobertura IC95 = {cov95*100:.1f}% "
                     f"muito abaixo de 95%. Regime mudou ou modelo inadequado.")

        st.divider()

        # ---- Por horizonte ----
        col_h, col_s = st.columns(2)
        with col_h:
            st.subheader("Por horizonte")
            by_h = bt.groupby("horizon").agg(
                n=("in95", "size"),
                cov95=("in95", "mean"),
                cov68=("in68", "mean"),
                mae=("abs_err", "mean"),
            ).round(3)
            by_h.index = [f"D+{h}" for h in by_h.index]
            st.dataframe(by_h, use_container_width=True)

        with col_s:
            st.subheader("Por cenário")
            by_s = bt.groupby("scenario").agg(
                n=("in95", "size"),
                cov95=("in95", "mean"),
                mae=("abs_err", "mean"),
                bias=("err", "mean"),
            ).round(3)
            st.dataframe(by_s, use_container_width=True)

        st.divider()

        # ---- Scatter previsto vs real ----
        st.subheader("Previsto × Realizado")
        fig2 = go.Figure()
        for mask, color, name in [
            (bt["in95"], "rgba(33,150,243,0.5)", "Dentro IC95"),
            (~bt["in95"], "rgba(244,67,54,0.7)", "Fora IC95"),
        ]:
            sub = bt[mask]
            fig2.add_trace(go.Scatter(
                x=sub["pred"], y=sub["real"], mode="markers",
                marker=dict(color=color, size=6), name=name))
        lo = min(bt["pred"].min(), bt["real"].min())
        hi = max(bt["pred"].max(), bt["real"].max())
        fig2.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                                  line=dict(color="grey", dash="dash"),
                                  name="Identidade", hoverinfo="skip"))
        fig2.update_layout(
            height=420, margin=dict(l=0, r=0, t=20, b=0),
            xaxis_title="Previsto (R$)", yaxis_title="Realizado (R$)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig2, use_container_width=True)

        # ---- Cobertura rolling ----
        st.subheader("Cobertura acumulada ao longo do tempo (D+10)")
        bt10 = bt[bt["horizon"] == 10].sort_values("target_date").copy()
        if len(bt10) > 2:
            bt10["cov_roll"] = bt10["in95"].expanding().mean()
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(
                x=bt10["target_date"], y=bt10["cov_roll"]*100,
                mode="lines", line=dict(color="#2196f3", width=2),
                name="Cobertura acumulada"))
            fig3.add_hline(y=95, line_dash="dash", line_color="red",
                           annotation_text="Alvo 95%")
            fig3.update_layout(
                height=320, margin=dict(l=0, r=0, t=20, b=0),
                yaxis_title="%", yaxis_range=[0, 105],
                showlegend=False)
            st.plotly_chart(fig3, use_container_width=True)

# ============================================================
# TAB 3 — Diagnóstico
# ============================================================
with t3:
    c1, c2, c3 = st.columns(3)
    c1.metric("Vol A (calmo)", f"{vA*100:.3f}%/dia",
              help=f"{vA*np.sqrt(252)*100:.1f}% a.a.")
    c2.metric("Vol B (tenso)", f"{vB*100:.3f}%/dia",
              help=f"{vB*np.sqrt(252)*100:.1f}% a.a.")
    c3.metric("Vol C (híbrido)", f"{vC*100:.3f}%/dia",
              help=f"{vC*np.sqrt(252)*100:.1f}% a.a.")

    st.subheader("Últimos 20 dias — classificação de regime")
    l20 = last_20.copy()
    l20["|ret|%"] = (l20["ret"].abs() * 100).round(2)
    l20["Data"] = l20.index.strftime("%d/%m/%Y")
    st.dataframe(
        l20[["Data", "usd", "|ret|%", "tipo"]]
        .rename(columns={"usd": "PTAX", "tipo": "Regime"})
        .iloc[::-1],
        use_container_width=True, hide_index=True,
    )

    st.subheader(f"Regra de decisão → cenário {cen}")
    st.markdown(f"""
- **Calmos consecutivos (fim):** `{calmos}`
- **Tensos/extremos em 5 dias:** `{tensos_5}`
- **σ20 / σ252:** `{ratio:.2f}`
- **Motivo:** {motivo}
""")

# ============================================================
# TAB 4 — Histórico (tabela de backtest)
# ============================================================
with t4:
    bt = run_backtest(str(last_date.date()), n_days=60)
    if bt.empty:
        st.info("Backtest indisponível.")
    else:
        st.subheader("Reconstrução: o que o modelo previu vs. o que aconteceu")

        horizonte = st.radio(
            "Horizonte",
            options=[1, 5, 10],
            format_func=lambda h: f"D+{h}",
            horizontal=True,
        )

        bt_h = (bt[bt["horizon"] == horizonte]
                .sort_values("target_date", ascending=False)
                .head(30)
                .copy())
        bt_h["Data"] = bt_h["target_date"].dt.strftime("%d/%m/%Y")
        bt_h["Feito em"] = bt_h["run_date"].dt.strftime("%d/%m/%Y")
        bt_h["Ponto"] = bt_h["pred"].round(4)
        bt_h["IC95"] = (bt_h["lo95"].round(4).astype(str) + " – " +
                        bt_h["hi95"].round(4).astype(str))
        bt_h["Real"] = bt_h["real"].round(4)
        bt_h["Erro"] = bt_h["err"].round(4)
        bt_h["✓/✗"] = bt_h["in95"].map({True: "✅", False: "❌"})

        st.dataframe(
            bt_h[["Data", "Feito em", "scenario", "Ponto", "IC95", "Real",
                  "Erro", "✓/✗"]]
            .rename(columns={"scenario": "Cenário"}),
            use_container_width=True, hide_index=True,
        )

        st.caption(
            f"Backtest rodado com {len(bt['run_date'].unique())} janelas de "
            f"previsão (últimos 60 dias úteis) × 10 horizontes = {len(bt)} obs."
        )

# ============================================================
# Rodapé
# ============================================================
st.divider()
st.caption(
    "Ponto = ruído. A banda é o que importa. "
    "Não é recomendação financeira. "
    "Fonte: BCB/SGS-1 (PTAX). "
    "Backtest reconstruído automaticamente a cada carregamento."
)
