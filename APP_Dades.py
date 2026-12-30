# ---------------------------
# Standard library
# ---------------------------
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional, Iterable
import contextlib
import html
import base64
import io
import json
import math
import sys
import traceback
import os
import re
import unicodedata
import warnings

# ---------------------------
# Third-party libraries
# ---------------------------
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # Importante: antes de pyplot en entornos sin display (ej. Streamlit)
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter
import matplotlib.colors as colors

import plotly.express as px
import plotly.graph_objects as go
import numpy_financial as npf

import geopandas as gpd
import shapely

import streamlit as st
import streamlit.components.v1 as components
import folium
from folium.plugins import FastMarkerCluster
from branca.element import MacroElement
from jinja2 import Template
from branca.utilities import color_brewer


# ---------------------------
# ReportLab (PDF)
# ---------------------------
from reportlab.lib import colors as rl_colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm

from reportlab.platypus import (
    SimpleDocTemplate,
    BaseDocTemplate,
    PageTemplate,
    Frame,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,           # Nota: Image de platypus
    KeepTogether,
    PageBreak,
    NextPageTemplate,
)
# Alias útil para diferenciar imágenes si lo prefieres en tu código:
from reportlab.platypus import Image as RLImage

from reportlab.platypus.flowables import CondPageBreak

def auto_spinner(func):
    def wrapper(*args, **kwargs):
        with st.spinner("Carregant dades..."):
            return func(*args, **kwargs)
    return wrapper

# ========== SECCIONS EN PROVES ==========
# Interruptor per a les seccions acabades però encara no publicades ("Viabilitat
# Financera"; la fitxa de demanda potencial ja és pública). Estan APAGADES per defecte, de manera
# que a producció no es veuen encara que el codi hi sigui; s'encenen només on hi ha
# el fitxer marcador (que està al .gitignore i, per tant, mai arriba al repositori)
# o la variable d'entorn.
#
# Substitueix el sistema anterior de mantenir dos fitxers (APP_Dades.py i
# APP_Dades_sin_ficha.py): cada correcció s'havia d'aplicar dues vegades i n'hi
# havia prou amb un despistat en fer commit per publicar sense voler el que
# encara no tocava. Ara hi ha un únic fitxer i el que decideix què es veu és
# l'entorn on s'executa, no quin fitxer es puja.
#
# Per veure-les en local: crear un fitxer buit anomenat ".seccions-en-proves" al
# costat d'aquest script, o executar amb APCE_SECCIONS_EN_PROVES=1.
SECCIONS_EN_PROVES = (
    os.getenv("APCE_SECCIONS_EN_PROVES") == "1"
    or (Path(__file__).resolve().parent / ".seccions-en-proves").exists()
)

# ========== COLORES / CONFIG ==========
# Paleta "Forest & Coral": mateixa estructura que "Navy & Coral" (primary i text
# diferents a propòsit, veure el bug documentat a memòria), però amb el primary
# en verd bosc en lloc de blau marí.
CSS_COLORS = {
    "bg": "#FDF9F2",
    "primary": "#C1571E",
    "accent": "#E3A94C",
    "text": "#34231A",
    "brand_dark": "#2F4A38"
}

# ========== TEMA CLAR / FOSC ==========
# Font única de veritat de la paleta clar/fosc de l'app (web, en viu). Es
# reinjecta com a variables CSS a cada rerun (apply_theme_css) segons
# st.session_state["theme"]. Els valors "light" reprodueixen exactament
# CSS_COLORS perquè no hi hagi dues fonts de veritat pel mode clar.
# No afecta el PDF/Matplotlib (document estàtic descarregable amb la
# paleta de marca fixa, independent del mode clar/fosc de la sessió web).
LIGHT_THEME = {
    "bg": CSS_COLORS["bg"],
    "surface": "rgba(255, 255, 255, 0.55)",
    "surface-solid": "#ffffff",
    "table-alt": CSS_COLORS["accent"],
    "primary": CSS_COLORS["primary"],
    "primary-hover": CSS_COLORS["accent"],
    "accent": CSS_COLORS["accent"],
    "text": CSS_COLORS["text"],
    "text-inverse": "#ffffff",
    "border": "rgba(193, 87, 30, 0.18)",
    "border-strong": "rgba(193, 87, 30, 0.28)",
    "focus": "rgba(52, 35, 26, 0.35)",
    "shadow": "rgba(0, 0, 0, 0.12)",
    "bar-previous": "#E49C6C",   # barra de l'any anterior a les targetes d'evolució (terracota clar; l'actual va en "primary")
}
DARK_THEME = {
    "bg": "#17130f",
    "surface": "rgba(255, 255, 255, 0.08)",
    "surface-solid": "#251d16",
    "table-alt": "#3a2818",
    "primary": "#e0975a",
    "primary-hover": "#5a3518",
    "accent": "#5a3518",
    "text": "#f2e6d8",
    "text-inverse": "#1a120b",
    "border": "rgba(224, 151, 90, 0.32)",
    "border-strong": "rgba(224, 151, 90, 0.46)",
    "focus": "rgba(224, 151, 90, 0.4)",
    "shadow": "rgba(0, 0, 0, 0.45)",
    "bar-previous": "#823613",
}
THEMES = {"light": LIGHT_THEME, "dark": DARK_THEME}


def apply_theme_css(theme_name: str):
    """Injecta les variables CSS --app-* del tema seleccionat com a <style>
    addicional, sobreescrivint els valors per defecte de main.css. Tot
    main.css (fons, text, menús, botons, taules, selectors) ja consumeix
    aquestes variables, així que un sol punt d'injecció temeja tota l'app."""
    palette = THEMES.get(theme_name, LIGHT_THEME)
    vars_css = "; ".join(f"--app-{k}: {v}" for k, v in palette.items())
    st.markdown(
        f"<style>:root {{ color-scheme: {theme_name}; {vars_css}; }}</style>",
        unsafe_allow_html=True,
    )


def st_plotly_chart(fig, **kwargs):
    """Embolcall de st.plotly_chart que aplica el tema clar/fosc actual
    (colors de text, eixos i llegenda) al vol. Cal fer-ho aquí en comptes
    de dins de cada funció generadora de gràfic perquè moltes estan
    cachejades amb @st.cache_data sense el tema com a argument: mutar la
    figura ja retornada (còpia pròpia de cada crida, no l'objecte cachejat)
    just abans de pintar-la evita haver de tocar les ~130 crides existents."""
    palette = THEMES.get(st.session_state.get("theme", "light"), LIGHT_THEME)
    # A Indicadors Territorials el títol del gràfic no va dins de la figura (13 px, petit): es treu i es pinta a sobre, com un
    # encapçalament més gran amb una barreta terracota (.grafic-titol a main.css). El text és exactament el mateix.
    if globals().get("selected_top") == "Indicadors Territorials":
        _titol = getattr(fig.layout.title, "text", None)
        if _titol:
            from html import escape as _escapa_html
            _net = re.sub(r"<[^>]+>", " ", str(_titol).replace("<br>", " ").replace("<br />", " "))
            st.markdown(f'<div class="grafic-titol">{_escapa_html(" ".join(_net.split()))}</div>', unsafe_allow_html=True)
            fig.update_layout(title=dict(text=""))
            # Sense títol a dins, el marge superior que se li reservava sobra: es retalla (la llegenda de dalt necessita uns 45 px).
            _marge_dalt = fig.layout.margin.t
            fig.update_layout(margin=dict(t=48 if _marge_dalt is None else max(int(_marge_dalt) - 30, 18)))
    if st.session_state.get("theme", "light") == "dark":
        _colors_a_mode_fosc(fig)
    fig.update_layout(
        font=dict(color=palette["text"]),
        legend=dict(font=dict(color=palette["text"])),
        title=dict(font=dict(color=palette["text"])),
    )
    # `color=` és una drecera que NOMÉS s'aplica als subcamps que no estiguin ja
    # definits: si la plantilla activa de Plotly fixa xaxis.tickfont.color (com fa la
    # plantilla fosca que Streamlit activava segons el navegador del visitant), la
    # drecera es queda sense efecte i les etiquetes dels eixos sortien gairebé
    # invisibles sobre el fons clar (contrast mesurat 1,15:1). Fixant tickfont i
    # title.font explícitament, el color queda a la figura i guanya a qualsevol
    # plantilla, així que els gràfics segueixen sempre l'interruptor clar/fosc de l'app.
    _eix = dict(
        color=palette["text"],
        tickfont_color=palette["text"],
        title_font_color=palette["text"],
        gridcolor=palette["border"],
        zerolinecolor=palette["border"],
    )
    fig.update_xaxes(**_eix)
    fig.update_yaxes(**_eix)
    return st.plotly_chart(fig, **kwargs)


# ---- Gràfics en pestanyes -------------------------------------------------------------------------------------------------
# Les pantalles de Producció tenen de 4 a 8 gràfics seguits. Amb GRAFICS_EN_PESTANYES = True es mostren de 2 en 2, en pestanyes
# (control segmentat, com les taules) i només es calcula la pestanya triada. PER TORNAR A L'ANTIC: posar-ho a False (tots els
# gràfics seguits i les pestanyes de tipologia de compravendes tornen a ser les de Streamlit, que ho calculen tot).
GRAFICS_EN_PESTANYES = True


def grafics_en_pestanyes(clau, pestanyes):
    """pestanyes: [(nom, dibuixa_esquerra, dibuixa_dreta), ...]. Cada pestanya és una parella de gràfics en dues columnes."""
    if GRAFICS_EN_PESTANYES and len(pestanyes) > 1:
        st.markdown('<div class="sel-centrat-anchor grafics-pestanyes-anchor"></div>', unsafe_allow_html=True)
        triada = st.radio("Gràfics", [p[0] for p in pestanyes], horizontal=True, key=f"graf_pestanyes_{clau}", label_visibility="collapsed")
        pestanyes = [p for p in pestanyes if p[0] == triada]
    for _nom, esquerra, dreta in pestanyes:
        col_esq, col_dre = st.columns((1, 1))
        with col_esq:
            esquerra()
        with col_dre:
            dreta()


def _tidy_produccio_web(dt, columnes, inici, fi, noms):
    if not all(c in dt.columns for c in columnes):
        return pd.DataFrame(columns=noms[1:])
    return tidy_Catalunya(dt, columnes, inici, fi, noms)


def _area_produccio_web(df, titol, eix, trim, colors=None):
    df = df.dropna(how="all")   # un trimestre sense dades es pintaria com un 0
    if df.empty:
        return
    if df.loc[df.index >= trim].gt(0).any().any():
        fig = area_plotly(df, df.columns.tolist(), titol, eix, trim)
        for traca, color in zip(fig.data, colors or []):
            traca.update(line_color=color, fillcolor=color)
        st_plotly_chart(fig, use_container_width=True, responsive=True)


def _tipologia_web(dt, geo, taula, cols, prefix, trim, fi):
    eix = "Habitatges iniciats" if prefix == "iniviv" else "Habitatges acabats"
    _area_produccio_web(taula[cols], f"{eix} per tipologia", eix, trim)

    noms = ["Plurifamiliars (en bloc)", "Unifamiliars adossats", "Unifamiliars aïllats"]
    camps = [f"{prefix}_{c}_{geo}" for c in ("block", "detach", "iso")]
    detall = _tidy_produccio_web(dt, ["Fecha"] + camps, f"{trim[:4]}-01-01",
                                f"{fi}-12-31", ["Data"] + noms).dropna(how="all")
    # El bloc ja és el plurifamiliar. No sumem les dues sèries.
    _area_produccio_web(detall, f"{eix} en bloc, adossats i aïllats", eix, trim,
                        colors=[COLOR_VERD, COLOR_DAURAT, COLOR_TERRACOTA])


def _superficie_web(dt, geo, taula, iniciats, tipus, fi):
    grup = "plurifamiliars" if tipus == "pluri" else "unifamiliars"
    _area_produccio_web(iniciats, f"Habitatges iniciats {grup} per superfície construïda",
                        "Habitatges iniciats", "2014T1")

    trams = ("50", "5175", "76100", "101125", "126150", "150")
    camps = [f"finviv_{tipus}_{tram}m2_{geo}" for tram in trams]
    acabats = _tidy_produccio_web(dt, ["Fecha"] + camps, "2014-01-01", f"{fi}-12-31",
                                 ["Data"] + iniciats.columns.tolist()).dropna(how="all")
    # Els trimestres es mostren tal com els publica la font, com als iniciats. Excepció: el 4T 2025 dels
    # plurifamiliars, on la font porta les columnes desplaçades i els trams no sumen el total.
    if tipus == "pluri" and "2025T4" in acabats.index:
        total = taula[f"Habitatges acabats {grup}"].reindex(acabats.index)
        dolent = (acabats.index == "2025T4") & acabats.sum(axis=1, min_count=len(trams)).ne(total)
        acabats = acabats.loc[~dolent]
    _area_produccio_web(acabats, f"Habitatges acabats {grup} per superfície construïda",
                        "Habitatges acabats", "2014T1")


def pestanyes_tipologia(clau):
    """Les tres tipologies de compravendes (total, nou, segona mà) com a (nom, codi, context): context és el lloc on pintar-la o None
    si no és la triada. Amb GRAFICS_EN_PESTANYES = False són les pestanyes de Streamlit de sempre (que calculen les tres)."""
    noms = [n for n, _ in COMPRAVENDES_TIPOLOGIES]
    if GRAFICS_EN_PESTANYES:
        st.markdown('<div class="sel-centrat-anchor grafics-pestanyes-anchor"></div>', unsafe_allow_html=True)
        triada = st.radio("Tipologia", noms, horizontal=True, key=f"tipologia_pestanyes_{clau}", label_visibility="collapsed")
        return [(n, t, st.container() if n == triada else None) for n, t in COMPRAVENDES_TIPOLOGIES]
    return [(n, t, ctx) for ctx, (n, t) in zip(st.tabs(noms), COMPRAVENDES_TIPOLOGIES)]


# ---- Selectors d'Indicadors Territorials: botons per a l'indicador i fletxes per a l'any ----------------------------------------
# L'indicador (3-4 opcions) era un desplegable; ara és una barra de botons (es veuen totes i es tria amb un clic). L'any era un
# desplegable de ~9 valors; ara és un selector amb fletxes (◀ 2026 ▶). Els municipis i les comarques, llistes llargues, continuen
# sent desplegables amb cerca. PER TORNAR ALS DESPLEGABLES: SELECTORS_AMB_BOTONS = False.
SELECTORS_AMB_BOTONS = True


def pestanyes_apartats(opcions, key):
    """Apartats d'una pàgina llarga com a pestanyes (abans, un índex d'enllaços que baixava per la pàgina): només es calcula i es
    veu l'apartat triat. Si la tria recordada ja no hi és (p. ex. canvia l'edició), torna al primer."""
    if st.session_state.get(key) not in opcions:
        st.session_state.pop(key, None)
    return st.radio("Apartat", opcions, horizontal=True, key=key, label_visibility="collapsed")


def barra_indicador(opcions, key, en_fila=False):
    """Indicador triat, com a barra de botons (o desplegable si SELECTORS_AMB_BOTONS és False). `en_fila=True`: es posa dins d'un
    contenidor `.sel-fila-anchor`, a la mateixa línia que l'any, i no porta la seva pròpia àncora de centrat."""
    if not SELECTORS_AMB_BOTONS:
        return st.selectbox("Indicador", opcions, key=key)
    if not en_fila:
        st.markdown('<div class="sel-centrat-anchor"></div>', unsafe_allow_html=True)
    return st.radio("Indicador", opcions, horizontal=True, key=key, label_visibility="collapsed")


def selector_any(clau, anys, index_any, etiqueta=True):
    """Any triat. Amb SELECTORS_AMB_BOTONS: ◀ 2026 ▶ (la tria es recorda a `_any_<clau>` encara que el selector no es pinti un temps;
    si l'any recordat ja no és a la llista, torna al per defecte). Sense: el desplegable de sempre."""
    anys = list(anys)
    if not SELECTORS_AMB_BOTONS:
        return st.selectbox("Any", anys, index_any, key=clau)
    estat = f"_any_{clau}"
    actual = st.session_state.get(estat)
    if actual not in anys:
        actual = anys[index_any]
    st.session_state[estat] = actual
    pos = anys.index(actual)

    def _mou(nou):
        st.session_state[estat] = nou

    with st.container():
        st.markdown('<div class="any-stepper-anchor"></div>', unsafe_allow_html=True)
        if etiqueta:
            st.markdown('<div class="any-stepper-etiqueta">Any</div>', unsafe_allow_html=True)
        c_prev, c_val, c_next = st.columns((1, 2, 1), vertical_alignment="center")
        with c_prev:
            st.button("◀", key=f"{clau}_prev", disabled=pos == 0, on_click=_mou, args=(anys[max(pos - 1, 0)],), use_container_width=True)
        with c_val:
            st.markdown(f'<div class="any-stepper-valor">{actual}</div>', unsafe_allow_html=True)
        with c_next:
            st.button("▶", key=f"{clau}_next", disabled=pos == len(anys) - 1, on_click=_mou, args=(anys[min(pos + 1, len(anys) - 1)],), use_container_width=True)
    return actual


# ---- Barra de selecció única d'Indicadors Territorials ----------------------------------------------------------------------
# Abans, sota el menú de territoris hi havia fins a tres files de botons (àmbit, tipus d'indicador i indicador). Ara tot és en una
# sola fila que es queda a dalt en baixar per la pàgina: territori (desplegable amb cerca), indicador (un panell amb totes les opcions
# agrupades) i any. La tria de l'indicador es desa a `_nav_<clau>` com a parella (tipus, indicador) i es recorda en canviar d'apartat.
_NAV_INDICADORS_VENDA = ("Producció", "Compravendes", "Preus", "Superfície")


# Les columnes dels territoris catalans. Els valors ("Venda", "Lloguer", "Altres indicadors"...) són els que llegeix la resta del
# codi; al panell i al botó es veuen els textos.
_COL_HABITATGE = ("Mercat de l'habitatge", [(("Venda", i), i, i) for i in _NAV_INDICADORS_VENDA])


def _col_lloguer(valor):
    return ("Mercat de lloguer", [(valor, "Contractes nous i rendes", "Contractes nous i rendes")])


def _nav_territori(titol, *opcions):
    """Els quatre indicadors del mercat de l'habitatge, el lloguer i una tercera columna pròpia del territori. opcions: [(apartat,
    text)]."""
    return [_COL_HABITATGE, _col_lloguer(("Lloguer", None)), (titol, [((a, None), text, text) for a, text in opcions])]


_NAV_ESPANYA = [
    ("Sector residencial", [(("Sector residencial", i), i, i) for i in ("Producció", "Compravendes", "Preus", "Sòl")]),
    ("Indicadors econòmics", [(("Indicadors econòmics", i), i, i)
                              for i in ("Índex de Preus al Consum (IPC)", "Consum de ciment", "Tipus d'interès", "Mercat hipotecari")]),
]
_NAV_CATALUNYA = [
    _COL_HABITATGE,
    _col_lloguer(("Lloguer", "Producció")),
    ("Indicadors econòmics", [(("Indicadors econòmics", i), i, i)
                              for i in ("Costos de construcció", "Mercat laboral", "Consum de Ciment", "Mercat hipotecari")]),
]
_NAV_PROVAMBIT = _nav_territori("Població i demanda", ("Demografia", "Demografia"))
_NAV_COMARQUES = _nav_territori("Població i demanda", ("Demografia", "Demografia"))
_NAV_MUNICIPIS = _nav_territori("Població i demanda", ("Altres indicadors", "Perfil socioeconòmic"),
                                ("Fitxa de demanda potencial", "Fitxa de demanda potencial"))
_NAV_DISTRICTES = _nav_territori("Població i demanda", ("Demografia i parc d'habitatge", "Demografia i parc d'habitatge"))

# Les províncies i els àmbits no són un apartat del menú: es trien al panell de territori de la barra de Catalunya, sota
# «Catalunya». Amb un territori triat es pinta la seva fitxa (els blocs "Províncies i àmbits").
TOT_CATALUNYA = "Catalunya"
CAT_PROVINCIES = ["Barcelona", "Girona", "Tarragona", "Lleida"]
CAT_AMBITS = ["Alt Pirineu i Aran", "Camp de Tarragona", "Comarques centrals", "Comarques gironines", "Metropolità", "Penedès",
              "Ponent", "Terres de l'Ebre"]


def territori_triat(clau):
    """Territori triat al panell `clau` (es recorda a `_mem_<clau>`): decideix si surt tot Catalunya o la fitxa d'un territori."""
    return st.session_state.get(f"_mem_{clau}", TOT_CATALUNYA)


def _canvi_territori_indicadors(abans, ara):
    """En passar de tot Catalunya a un territori, o a l'inrevés, es manté l'indicador si també hi és; si no, tipus_triat posa el
    primer."""
    if (abans == TOT_CATALUNYA) == (ara == TOT_CATALUNYA):
        return
    a_territori = ara != TOT_CATALUNYA
    origen, desti = ("catalunya", "provambit") if a_territori else ("provambit", "catalunya")
    tipus, indicador = st.session_state.get(f"_nav_{origen}", ("Venda", "Producció"))
    if tipus == "Lloguer":   # el mateix apartat, desat amb un indicador diferent a cada nivell
        indicador = None if a_territori else "Producció"
    st.session_state[f"_nav_{desti}"] = (tipus, indicador)


def _canvi_territori_oferta(abans, ara):
    """Conserva la fitxa de descripció quan es canvia de nivell territorial."""
    if (abans == TOT_CATALUNYA) != (ara == TOT_CATALUNYA):
        if OFERTA_ES_1S:   # els apartats de Catalunya i els d'un territori són diferents: s'obre el primer
            st.session_state.pop("_nav_oferta_prov" if ara != TOT_CATALUNYA else "_nav_oferta_cat", None)
            return
        origen, desti = "_nav_oferta_cat", "_nav_oferta_prov"
        if ara == TOT_CATALUNYA:
            origen, desti = desti, origen
        st.session_state[desti] = st.session_state.get(origen)


def selector_territori(clau, provincies, ambits, en_canviar):
    """Botó amb el territori triat que obre el panell: tot Catalunya a dalt i, en dues columnes, les províncies i els àmbits."""
    triat = territori_triat(clau)
    if triat not in [*provincies, *ambits]:
        triat = TOT_CATALUNYA

    def _tria(nom):
        en_canviar(territori_triat(clau), nom)
        st.session_state[f"_mem_{clau}"] = nom
        st.session_state["_nav_tries"] = st.session_state.get("_nav_tries", 0) + 1
        st.session_state["_nav_tancar"] = "territori"
        st.session_state["_nav_baixa"] = False

    def _boto(nom):
        st.button(nom, key=f"terr_{clau}_{nom}", type="primary" if nom == triat else "secondary", on_click=_tria, args=(nom,),
                  use_container_width=True)

    etiqueta = triat if triat == TOT_CATALUNYA else f"{'Província' if triat in provincies else 'Àmbit'} · {triat}"
    st.markdown('<div class="terr-anchor"></div>', unsafe_allow_html=True)
    with st.popover(etiqueta, use_container_width=True):
        st.markdown('<div class="nav-panell nav-panell-terr"></div>', unsafe_allow_html=True)
        _boto(TOT_CATALUNYA)
        grups = (("Províncies", provincies), ("Àmbits territorials", ambits))
        for columna, (titol, noms) in zip(st.columns((1, 1.25)), grups):
            with columna:
                st.markdown(f'<div class="nav-grup">{titol}</div>', unsafe_allow_html=True)
                for nom in noms:
                    _boto(nom)
    return triat


def tipus_triat(clau, grups):
    """(tipus, indicador) triat a la barra de `clau`, abans de pintar-la (els clics ja han actualitzat l'estat)."""
    valors = [v for _, opcions in grups for v, _, _ in opcions]
    triat = st.session_state.get(f"_nav_{clau}")
    if triat not in valors:
        triat = valors[0]
    st.session_state[f"_nav_{clau}"] = triat
    return triat


def barra_seleccio():
    """(fila, panell) de la barra única. Al `panell` hi van els filtres; a la `fila`, el que canvia de mode (comparativa)."""
    fila = st.container()
    with fila:
        st.markdown('<div class="sel-fila-anchor barra-nav-anchor"></div>', unsafe_allow_html=True)
        panell = st.container()
    with panell:
        st.markdown('<div class="sel-fila-anchor filtres-anchor"></div>', unsafe_allow_html=True)
    return fila, panell


def tria_indicador(clau, grups, baixa=False):
    """Botó amb l'indicador triat que obre el panell amb totes les opcions agrupades. grups: [(títol de la columna,
    [((tipus, indicador), text al panell, text al botó)])]. Retorna (tipus, indicador)."""
    triat = tipus_triat(clau, grups)
    textos = {v: curt for _, opcions in grups for v, _, curt in opcions}

    def _tria(valor):
        st.session_state[f"_nav_{clau}"] = valor
        st.session_state["_nav_tries"] = st.session_state.get("_nav_tries", 0) + 1
        st.session_state["_nav_tancar"] = "indicador"
        st.session_state["_nav_baixa"] = baixa

    with st.popover(textos[triat], use_container_width=True):
        classe = "nav-panell nav-panell-sol" if len(grups) == 1 else "nav-panell"   # una sola columna: panell estret
        st.markdown(f'<div class="{classe}"></div>', unsafe_allow_html=True)
        for columna, (titol, opcions) in zip(st.columns(len(grups)), grups):
            with columna:
                st.markdown(f'<div class="nav-grup">{titol}</div>', unsafe_allow_html=True)
                for valor, text, _ in opcions:
                    st.button(text, key=f"nav_{clau}_{valor[0]}_{valor[1]}", type="primary" if valor == triat else "secondary",
                              on_click=_tria, args=(valor,), use_container_width=True)
    return triat


def tanca_panell_indicador(fila):
    """Streamlit (1.37) deixa el panell obert després de triar: un petit script el tanca prement el seu mateix botó (el primer de
    cada popover: el de territori és el primer popover de la barra i el d'indicador, l'últim). Depèn del marcatge de Streamlit; si en una altra versió deixés de
    funcionar, l'única conseqüència és que el panell es quedaria obert."""
    quin = st.session_state.pop("_nav_tancar", False)
    if not quin:
        return
    # Va al final de la fila de la barra: així no desplaça els elements de la pàgina que hi ha a sota.
    with fila:
        st.markdown('<div class="nav-tanca-anchor"></div>', unsafe_allow_html=True)
        components.html(f"""<script>/* {st.session_state.get('_nav_tries', 0)} */
const d = window.parent.document;
const a = d.querySelector('.barra-nav-anchor');
const p = a ? a.closest('[data-testid="stVerticalBlockBorderWrapper"]').querySelectorAll('[data-testid="stPopover"]') : [];
if (p.length && d.querySelector('[data-testid="stPopoverBody"]')) p[{0 if quin == "territori" else "p.length - 1"}].querySelector('button').click();
</script>""", height=0)


def tria_apartat(clau, apartats):
    """Apartat triat d'una pàgina de l'Estudi d'Oferta: el mateix botó amb panell que els indicadors, en una sola columna."""
    return tria_indicador(clau, [("Apartats", [((a, None), a, a) for a in apartats])], baixa=True)[0]


def baixa_a_apartat():
    """Després de triar un apartat, deixa a la vista on comença (marca .apartat-inici): a la fitxa d'una província o d'un àmbit els
    apartats són sota la taula i, sense això, semblaria que no ha canviat res. Es crida al final de la pàgina, amb el contingut ja
    pintat."""
    if not st.session_state.pop("_nav_baixa", False):
        return
    st.markdown('<div class="nav-tanca-anchor"></div>', unsafe_allow_html=True)
    components.html(f"""<script>/* {st.session_state.get('_nav_tries', 0)} */
const w = window.parent;
setTimeout(function () {{
  const a = w.document.querySelector('.apartat-inici');
  if (!a) return;
  const y = a.getBoundingClientRect().top;
  if (y < parseFloat(w.getComputedStyle(a).scrollMarginTop) - 10 || y > w.innerHeight * 0.6) a.scrollIntoView({{behavior: 'smooth', block: 'start'}});
}}, 600);
</script>""", height=0)


# ---- Colors dels gràfics: l'únic lloc on es defineixen (web, Estudi d'Oferta i PDF) -----------------------------------------
# Paleta validada (daltonisme, saturació i contrast) sobre el fons crema i, amb els equivalents de COLORS_MODE_FOSC, sobre el
# fons fosc. El color segueix el CONCEPTE i no l'ordre de la sèrie (vegeu colors_series): un total sempre és marró fosc, l'obra
# nova / els iniciats terracota, la segona mà / els acabats blau, etc.
COLOR_TERRACOTA = "#C1571E"
COLOR_BLAU = "#3373C4"
COLOR_VERD = "#0E9A80"
COLOR_DAURAT = "#D09400"
COLOR_VIOLETA = "#7656B8"
COLOR_ROSA = "#C2487A"
COLOR_TOTAL = "#4A3B32"      # totals i territori de referència (Catalunya, Espanya)
COLOR_CONTEXT = "#BFAF9F"    # el que fa de fons: any anterior, resta d'un rànquing, «Sense dades»
# Categories amb ordre (trams de superfície, grandària de la llar, certificat energètic): un sol to, de menys a més.
RAMPA_TERRACOTA = ["#E49C6C", "#D77C41", "#C1571F", "#A24619", "#823613", "#62280D"]
# Sèries sense concepte propi (territoris comparats, zones d'origen, tipus de cost...): aquest ordre, sempre.
PLOTLY_PALETTE = [COLOR_TERRACOTA, COLOR_BLAU, COLOR_VERD, COLOR_DAURAT, COLOR_VIOLETA, COLOR_ROSA]
# Mode fosc: cada color clar i el seu equivalent (l'aplica st_plotly_chart just abans de pintar).
COLORS_MODE_FOSC = {
    COLOR_TERRACOTA: "#D96C2C", COLOR_BLAU: "#4A8BD8", COLOR_VERD: "#1FA68B", COLOR_DAURAT: "#BF8A00",
    COLOR_VIOLETA: "#8367CC", COLOR_ROSA: "#D86A96", COLOR_TOTAL: "#E8D9C8", COLOR_CONTEXT: "#6E6258",
    **dict(zip(RAMPA_TERRACOTA, ["#8A421B", "#AD5022", "#CC6229", "#E08149", "#EFA374", "#F9C9A8"])),
    "#4A1E0A": "#FFE0CC",
}

GLOBAL_PALETTE = {   # noms que fa servir el PDF
    "total": COLOR_TOTAL,
    "segunda_ma": COLOR_BLAU,
    "nou": COLOR_TERRACOTA,
    "unifamiliar": COLOR_DAURAT,
    "plurifamiliar": COLOR_VERD,
}


def rampa_ordinal(n):
    """n colors de la rampa terracota repartits de clar a fosc (fins a 6; si en calen més, la rampa es repeteix)."""
    if n <= 1:
        return [RAMPA_TERRACOTA[2]][:n]
    if n <= len(RAMPA_TERRACOTA):
        return [RAMPA_TERRACOTA[int(i * (len(RAMPA_TERRACOTA) - 1) / (n - 1) + 0.5)] for i in range(n)]
    return [RAMPA_TERRACOTA[i % len(RAMPA_TERRACOTA)] for i in range(n)]


def _color_concepte(nom):
    n = str(nom).strip().lower()
    if "plurifam" in n:
        return COLOR_VERD
    if "unifam" in n:
        return COLOR_DAURAT
    if re.search(r"segona mà|acabats|definitiv", n):
        return COLOR_BLAU
    # «nou» només com a categoria d'habitatge: hi ha municipis que en porten la paraula (la Nou de Gaià).
    if re.search(r"obra nova|habitatge nou|iniciats|provisional|^nou$", n):
        return COLOR_TERRACOTA
    if re.search(r"\btotal\b", n) or n in ("catalunya", "espanya"):
        return COLOR_TOTAL
    return None


def colors_series(noms):
    """Un color per a cada sèrie d'un gràfic, a partir dels seus noms: «Sense ...» en gris; trams de superfície en rampa; si el nom
    diu un concepte (total, nou, segona mà, unifamiliar...), el seu color; la resta, els de PLOTLY_PALETTE en ordre. Si dues sèries
    compartirien color de concepte (p. ex. provisionals de promotor públic i privat), es reparteixen en ordre."""
    noms = [str(n) for n in noms]
    sortida = [COLOR_CONTEXT if n.strip().lower().startswith("sense ") else None for n in noms]
    pendents = [i for i, c in enumerate(sortida) if c is None]
    if len(pendents) >= 2 and len(pendents) <= len(RAMPA_TERRACOTA) and all(re.search(r"\d\s*m\s?[²2]", noms[i]) for i in pendents):
        for i, color in zip(pendents, rampa_ordinal(len(pendents))):
            sortida[i] = color
        return sortida
    conceptes = {i: _color_concepte(noms[i]) for i in pendents}
    trobats = [c for c in conceptes.values() if c is not None]
    if len(trobats) != len(set(trobats)):
        conceptes = {i: None for i in pendents}
    if len(pendents) == 1 and conceptes[pendents[0]] == COLOR_TOTAL:
        conceptes[pendents[0]] = None   # una sola sèrie: el color principal
    lliures = [c for c in PLOTLY_PALETTE if c not in conceptes.values()]
    seguent = 0
    for i in pendents:
        if conceptes[i] is not None:
            sortida[i] = conceptes[i]
        else:
            sortida[i] = lliures[seguent % len(lliures)]
            seguent += 1
    return sortida


def _colors_a_mode_fosc(fig):
    """Canvia, a la figura ja construïda, cada color de la paleta clara pel seu equivalent del mode fosc."""
    def _canvia(v):
        if isinstance(v, str):
            return COLORS_MODE_FOSC.get(v.upper(), v)
        if isinstance(v, (list, tuple)):
            return [_canvia(x) for x in v]
        return v

    for traca in fig.data:
        for propietat in ("marker.color", "marker.colors", "marker.line.color", "line.color", "fillcolor"):
            try:
                valor = traca[propietat]
            except (KeyError, ValueError):
                continue
            if isinstance(valor, (str, list, tuple)):
                traca[propietat] = _canvia(valor)
    for forma in fig.layout.shapes:
        if forma.line.color:
            forma.line.color = _canvia(forma.line.color)


# Noms llargs (catalá) de les variables d'idescat_muns / df_mun_idescat, usats a la
# pestanya "Altres indicadors" (Municipis) i a l'"Informe de mercat" del PDF.
# Únic punt de manteniment: abans hi havia aquest mateix diccionari duplicat als dos llocs.
NOMBRE_VARIABLES_IDESCAT = {
    "AfiliatSS_Agricultura": "Afiliats a la Seguretat Social – Agricultura",
    "AfiliatSS_Construcció": "Afiliats a la Seguretat Social – Construcció",
    "AfiliatSS_Indústria": "Afiliats a la Seguretat Social – Indústria",
    "AfiliatSS_Serveis": "Afiliats a la Seguretat Social – Serveis",
    "AfiliatSS_Total": "Afiliats a la Seguretat Social – Total",
    "Atur registrat_Total": "Atur registrat – Total",
    "IRPF_Base_imposable": "Base imposable mitjana de l’IRPF (€)",
    "Matrimonis_Total": "Nombre de matrimonis",
    "Naixements_Total": "Nombre de naixements",
    "Parc_vehicles_Total": "Parc total de vehicles",
    "Pensionistes_Total": "Nombre de pensionistes",
    "Residus_mun_per_capita": "Residus municipals per càpita (kg/hab/dia)",
    "poblacio_activa": "Població activa",
    "poblacio_ocupada": "Població ocupada",
    "poblacio_desocupada": "Població desocupada",
    "poblacio_inactiva": "Població inactiva",
    "Població total": "Població total",
    "Creixement població interanual": "Creixement interanual de la població",
    "Població 25–34 anys (% sobre total)": "Població de 25 a 34 anys (% sobre total)",
    "Població 35–44 anys (% sobre total)": "Població de 35 a 44 anys (% sobre total)",
    "Naixements sobre població": "Naixements sobre població total (%)",
    "Matrimonis sobre població": "Matrimonis sobre població total (%)",
}

# Anys d'inici de les taules del PDF de la fitxa municipal (i només d'aquestes).
TABLE_TRIM_START_YEAR = 2023
TABLE_ANNUAL_START_YEAR = 2014
# Any d'inici de les taules trimestrals EN PANTALLA. No té res a veure amb les dues
# constants de sobre, que són del PDF, ni amb les descàrregues Excel, que mantenen
# el rang d'anys de sempre.
TAULES_PANTALLA_ANY_INICI = 2022
SERIES_START_YEAR = 2014
TITLE_SPACING_CM = 0.6
# Mida de pàgina del PDF de l'informe de mercat: panoràmica 16:9 (com una diapositiva
# de PowerPoint, 33,87 x 19,05 cm) en lloc de l'A4 apaïsat (29,7 x 21 cm, ràtio 1,41)
# que es feia servir abans i que quedava massa "quadrat".
PDF_PAGE_SIZE = (33.87 * cm, 19.05 * cm)
CURRENT_YEAR_LIMIT = 2026  # Límit superior (any) de les dades disponibles; únic punt a actualitzar cada any
# Distinció entre tres conceptes que sovint es confonen:
#  - datetime.now().year   -> l'any real d'avui (rellotge del sistema). Només s'ha
#    d'usar per a metadades (data de generació d'un informe, nom de fitxer), MAI
#    per decidir quines dades mostrar.
#  - CURRENT_YEAR_LIMIT     -> l'any més recent per al qual hi ha dades carregades
#    (es manté manualment, en aquesta constant, cada vegada que s'actualitzen les
#    dades — no depèn del rellotge).
#  - LAST_CLOSED_YEAR       -> l'últim any complet/tancat amb dades anuals fiables
#    (CURRENT_YEAR_LIMIT - 1). És el que s'ha d'usar per decidir quin és l'"any
#    anterior" a l'hora de triar entre dada anual tancada i estimació mensual/
#    trimestral parcial (indicator_year, gràfics de barres anuals, KPIs del PDF).
LAST_CLOSED_YEAR = CURRENT_YEAR_LIMIT - 1
# Períodes que la font ha d'haver publicat perquè un any en curs passi a ser el
# seleccionat per defecte als desplegables d'any (vegeu year_selector_options).
MIN_TRIMESTRES_ANY_PER_DEFECTE = 2
MIN_MESOS_ANY_PER_DEFECTE = 6

# ========== VIABILITAT DE PROMOCIÓ ==========
# Hipòtesis fixes replicades tal com estan a Viabilidad_promocion/APP_Dades.py
# (mateixos percentatges i estructura de capital validats en aquella app).
# No es toca res de Viabilidad_promocion; és només codi de referència.
VIAB_MAX_TRIM = 10  # nombre fix de trimestres (T0..T9)
VIAB_RECURSOS_PROPIS_PCT = 0.40  # 40% recursos propis / 60% crèdit sobre ingressos per vendes
VIAB_CREDIT_PCT = 0.60
VIAB_OTROS_SOLAR_PCT = 0.03
VIAB_HONORARIS_PCT = 0.07
VIAB_LLICENCIES_PCT = 0.05
VIAB_GASTOS_LEGALS_PCT = 0.02
VIAB_ALTRES_EDIF_PCT = 0.03
VIAB_ADMIN_PROMOCIO_PCT = 0.05
VIAB_COMERCIALITZACIO_PCT = 0.05
VIAB_IVA_SOLAR_PCT = 0.16
VIAB_IVA_EDIFICACIO_PCT = 0.07
VIAB_GASTOS_CONSTITUCIO_PCT = 0.01
VIAB_MIN_UNITATS_OFERTA = 5  # mínim d'habitatges nous en oferta (Atlas) per considerar el preu/m² representatiu

# ========== MAPA BASE DELS MAPES ==========
# Fons dels mapes (folium i Plotly). Abans es feien servir els mapes base de CARTO
# ("CartoDB positron"/"voyager"/"dark_matter" a folium, mapbox_style="carto-positron"
# a Plotly), però CARTO ha passat a exigir clave d'API: les seves tessel·les arriben
# amb la marca d'aigua "API KEY REQUIRED" impresa a sobre (2026-09-07, visible a la
# web publicada). ESRI World Light/Dark Gray fa la mateixa funció -- fons gris
# minimalista que deixa destacar les dades -- sense clau ni registre.
# Nota: l'ordre de la URL és {z}/{y}/{x} (ESRI), no {z}/{x}/{y}.
TILES_CLAR = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"
TILES_FOSC = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"
TILES_ATRIBUCIO = "Esri, HERE, Garmin, © OpenStreetMap contributors"
# Últim zoom amb tesel·les reals d'aquests dos mapes base: des del 17 el servidor d'Esri
# retorna sempre la mateixa imatge grisa "Map data not yet available" (comprovat
# 2026-09-23). Amb max_native_zoom, als zooms 17-18 Leaflet amplia la tesel·la del 16 en
# comptes de pintar el quadre gris; cal poder arribar al 18 per separar els habitatges.
TILES_ZOOM_NATIU_MAX = 16

# Alçada única de tots els mapes folium, en px: és l'alçada de l'iframe de
# components.html on es mostren (vegeu mostra_mapa_folium), i el mapa l'omple sencer.
# Abans es mostraven amb streamlit-folium 0.22, que calculava malament aquesta alçada
# (iframes de 2.200-3.100 px per a mapes de 700 px) i calia forçar-la per CSS.
MAPA_ALCADA = 720

# ========== RUTES / FITXERS EXTERNS ==========
CSS_FILE = "main.css"
LOGO_APCE = "Resources/logos/APCE_mod_transparent.png"
LOGO_APCE_WEB = "Resources/logos/APCE_mod_transparent.png"
LOGO_APCE_WEB_DARK = "Resources/logos/APCE_mod_dark.png"
LOGO_CLOSING = "Resources/logos/APCE_serveis1_transparent.png"
SHAPEFILE_MUN = "Resources/JSON/shapefile_mun.geojson"
DATA_FILE_DEMANDA_POTENCIAL = "Resources/JSON/DT_indicadors_demanda_potencial.json"
DATA_FILE_SIMPLE = "Resources/JSON/DT_simple.json"
# ESTUDI D'OFERTA D'OBRA NOVA (Atlas): l'edició publicada. És l'únic que s'ha de canviar en publicar un semestre nou (i afegir-ne la base
# a ATLAS_BASES). Decideix la base, els semestres que s'ensenyen (el publicat i el mateix de l'any anterior; els altres, no) i la plantilla
# de l'apartat: la dels primers semestres, provisional i simplificada (funcions oferta1s_), o la completa, la dels segons.
# També val per a l'oferta de Municipis, el PDF municipal i Viabilitat.
OFERTA_PUBLICADA = "2026_H1"   # "2026_H2" quan es publiqui l'informe de tancament del 2026
ATLAS_BASES = {
    "2026_H1": ("Resources/JSON/BBDD_Atlas_trimmed.json", "Resources/JSON/BBDD_Promociones.json"),
    "2026_H2": ("Resources/JSON/BBDD_Atlas_Habitatges_jul-nov.json", "Resources/JSON/BBDD_Atlas_Promocions_jul-nov.json"),
}
DATA_FILE_ATLAS_OFERTA, DATA_FILE_ATLAS_PROMOCIONS = ATLAS_BASES[OFERTA_PUBLICADA]
OFERTA_ES_1S = OFERTA_PUBLICADA.endswith("_H1")
ATLAS_PERIODES = [f"{int(OFERTA_PUBLICADA[:4]) - 1}{OFERTA_PUBLICADA[4:]}", OFERTA_PUBLICADA]   # un sol semestre per any
ATLAS_ANY = int(OFERTA_PUBLICADA[:4])   # any de l'oferta (i l'anterior, per comparar): no depèn de CURRENT_YEAR_LIMIT

# Informes sectorials APCE (PDF complet allotjat a apcebcn.cat): la imatge de portada
# (ja present a la carpeta del projecte) enllaça amb el PDF corresponent.
INFORMES_SECTORIALS = [
    {"any": 2025, "img": "Resources/informes/Informe-sectorial-CATALUNYA_2025_FINAL.jpg", "url": "https://apcebcn.cat/wp-content/uploads/2026/07/Informe-Sectorial-2025.pdf"},
    {"any": 2024, "img": "Resources/informes/Informe-sectorial-CATALUNYA_2024_FINAL.jpg", "url": "https://apcebcn.cat/wp-content/uploads/2025/07/Informe-Sectorial-2024.pdf"},
    {"any": 2023, "img": "Resources/informes/Informe-sectorial-CATALUNYA_2023_FINAL.jpg", "url": "https://apcebcn.cat/wp-content/uploads/2024/08/Informe-Sectorial-2023.pdf"},
    {"any": 2022, "img": "Resources/informes/Informe-sectorial-CATALUNYA_2022_FINAL.jpg", "url": "https://apcebcn.cat/wp-content/uploads/2023/07/informe-sectorial-2022.pdf"},
]
# Informes de conjuntura del sector: l'informe estadístic i les tres notes. Cada miniatura
# enllaça amb el PDF, com els informes sectorials. Les notes, amb el PDF d'apcebcn.cat ("url");
# l'informe estadístic, amb el PDF més recent de la carpeta de sota ("pdf_local"), perquè
# s'obri en una pestanya nova (vegeu _url_pdf_obert). Les miniatures són JPEG de 570x795
# (3x la mida a pantalla) a Resources/informes/.
INFORMES_CONJUNTURA = [
    {"titol": "Informe estadístic de conjuntura", "img": "Resources/informes/Informe-estadistic-conjuntura.jpg", "pdf_local": True},
    {"titol": "Nota de conjuntura mensual", "img": "Resources/informes/Nota-conjuntura-mensual_2026-11.jpg", "url": "https://apcebcn.cat/wp-content/uploads/2026/12/Novembre_nota26_CAT.pdf"},
    {"titol": "Nota de conjuntura no residencial", "img": "Resources/informes/Nota-no-residencial_2026-1S.jpg", "url": "https://apcebcn.cat/wp-content/uploads/2026/10/32-Conjuntura-no-residencial_1r_SEM_2026-CAT.pdf"},
    {"titol": "Nota de conjuntura de lloguer", "img": "Resources/informes/Nota-lloguer_2026T2.jpg", "url": "https://apcebcn.cat/wp-content/uploads/2026/11/30-Nota-de-lloguer-26T2_CAT.pdf"},
]
# Informe estadístic de conjuntura: l'app enllaça amb el PDF més recent d'aquesta
# carpeta (vegeu _informe_conjuntura_actual). Per publicar-ne una edició nova n'hi ha prou de
# substituir-hi el PDF -- mantenint la data de la ponència "dd.mm.aa" al nom -- i fer push:
# el codi no es toca. L'HTML que genera el mateix procés no es puja (.gitignore).
CARPETA_INFORME_CONJUNTURA = "Resources/Informe general"

# ========== FORMATEO ==========
def _mpl_finish(fig) -> bytes:
    buf = io.BytesIO()
    try:
        fig.tight_layout()
    except Exception:
        pass
    fig.savefig(buf, format="png", dpi=190, bbox_inches="tight", facecolor=CSS_COLORS["bg"])
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()

def _try_num_col(col):
    """Converteix una columna a numèric si es pot; si no, la deixa igual (substitueix
    pd.to_numeric(..., errors='ignore'), obsolet des de pandas 2.2)."""
    try:
        return pd.to_numeric(col)
    except (ValueError, TypeError):
        return col

# ========== DT_indicadors_demanda_potencial.json: reconciliació de noms i reshape ==========
# El nou JSON consolidat nombra municipis/districtes amb l'article en majúscula
# ("Ampolla, L'"), mentre que Maestro_MUN_COM_PROV.xlsx el porta en minúscula
# ("Ampolla, l'"). Un casefold() resol tots els casos excepte 4 municipis amb
# nom oficial realment diferent (verificat manualment contra el maestro).
MUN_ALIAS_DP = {
    "bigues i riells": "Bigues i Riells del Fai",
    "castell-platja d'aro": "Castell d'Aro, Platja d'Aro i s'Agaró",
    "sant carles de la ràpita": "Ràpita, la",
    "masarac i vilarnadal": "Masarac",
}

# Traducció prefix-nou -> prefix-antic per a df_mun_idescat: reconstrueix la
# columna "variable" amb la mateixa convenció (accents, "Atur registrat" amb
# espai, poblacio_activa en minúscula) que ja esperen NOMBRE_VARIABLES_IDESCAT
# i _map_df_mun_idescat_basic, per no haver de tocar cap dels dos diccionaris.
IDESCAT_PREFIX_MAP_DP = {
    "AfiliatSS_Agricultura": "AfiliatSS_Agricultura",
    "AfiliatSS_Construccio": "AfiliatSS_Construcció",
    "AfiliatSS_Industria": "AfiliatSS_Indústria",
    "AfiliatSS_Serveis": "AfiliatSS_Serveis",
    "AfiliatSS_Total": "AfiliatSS_Total",
    # Nomes es manté "Total": el desglossament per sectors (Agricultura/
    # Construcció/Indústria/Serveis) està sempre buit a la font actual
    # (DT_indicadors_demanda_potencial.json) per als 947 municipis, i s'ha
    # tret de l'app (Altres indicadors i PDF) a petició de l'usuari.
    "Atur_registrat_Total": "Atur registrat_Total",
    "IRPF_Base_imposable_declarant": "IRPF_Base_imposable",
    "Pensionistes_Total": "Pensionistes_Total",
    "Parc_vehicles_Total": "Parc_vehicles_Total",
    "Residus_mun_Per_capita": "Residus_mun_per_capita",
    "Poblacio_activitat_Activa": "poblacio_activa",
    "Poblacio_activitat_Ocupada": "poblacio_ocupada",
    "Poblacio_activitat_Desocupada": "poblacio_desocupada",
    "Poblacio_activitat_Inactiva": "poblacio_inactiva",
    "Matrimonis_Total": "Matrimonis_Total",
    "Naixements_Total": "Naixements_Total",
}
# df_pob_ine: prefixos ja pre-agregats al nou JSON, sense equivalent antic a traduir.
POB_INE_PREFIX_MAP_DP = {"pob2535": "pob2535", "pob3544": "pob3544", "estrangers": "estrangers"}


def _build_name_lookup_dp(raw_names, canonical_names, alias_map):
    """Retorna {nom_cru_al_json: nom_canònic_del_maestro}, resolent per casefold
    i pels alies manuals (noms oficials diferents entre el JSON i el maestro)."""
    cf_lookup = {str(c).casefold(): str(c) for c in canonical_names}
    lookup = {}
    for raw in raw_names:
        cf = raw.casefold()
        if cf in cf_lookup:
            lookup[raw] = cf_lookup[cf]
        elif cf in alias_map:
            lookup[raw] = alias_map[cf]
    return lookup


def _extract_wide_dp(df_dp: pd.DataFrame, prefix: str, name_lookup: dict) -> pd.DataFrame:
    """Extreu totes les columnes '{prefix}_{nom_cru}' de df_dp (índex = any),
    renombrades amb el nom canònic del maestro."""
    cols = {
        f"{prefix}_{raw}": f"{prefix}_{canon}"
        for raw, canon in name_lookup.items()
        if f"{prefix}_{raw}" in df_dp.columns
    }
    return df_dp[list(cols.keys())].rename(columns=cols)


def _melt_long_dp(df_dp: pd.DataFrame, prefix_map: dict, name_lookup: dict) -> pd.DataFrame:
    """Construeix un DataFrame llarg (columna 'variable' + una columna per any) a
    partir dels prefixos de df_dp, traduïts via prefix_map, per a tots els noms de
    name_lookup. Reprodueix la forma que ja esperen df_mun_idescat / df_pob_ine
    (get_year_val / latest_year_value filtren per df["variable"]==v)."""
    years = [str(y) for y in df_dp.index]
    records = []
    for new_prefix, old_prefix in prefix_map.items():
        for raw, canon in name_lookup.items():
            col = f"{new_prefix}_{raw}"
            if col not in df_dp.columns:
                continue
            rec = {"variable": f"{old_prefix}_{canon}"}
            rec.update(zip(years, df_dp[col].values))
            records.append(rec)
    return pd.DataFrame(records)

def _format_thousands(x, pos=None):
    try:
        s = f"{x:,.0f}"
        return s.replace(",", ".")
    except Exception:
        return str(x)

def _format_df_thousands(df: pd.DataFrame) -> pd.DataFrame:
    df2 = df.copy()
    for c in df2.columns:
        if pd.api.types.is_numeric_dtype(df2[c]):
            df2[c] = df2[c].map(lambda v: f"{v:,.0f}".replace(",", ".") if pd.notnull(v) else "")
    return df2

def _delta_fmt(delta_str: Optional[str]) -> str:
    if not delta_str:
        return ""
    try:
        val = float(str(delta_str).replace("%", "").replace(",", "."))
    except Exception:
        return f"{delta_str}"
    if round(val, 1) == 0:   # sense canvi (o un canvi que arrodonit és 0,0 %): ni puja ni baixa
        return "<font color='#777777'>= 0,0%</font>"
    arrow = "▲" if val > 0 else "▼"
    color = "#1b7f3a" if val > 0 else "#b00020"
    val_str = f"{abs(val):.1f}".replace(".", ",")
    return f"<font color='{color}'>{arrow} {val_str}%</font>"

# ========== FORMATO NUMÉRICO ESPAÑOL (miles con punto, decimales con coma) ==========
# Únic punt de control del format numèric de tota l'app (mètriques, taules, PDF).
_ES_NUM_RE = re.compile(r"-?\d[\d.,]*")

def _es_num_str(s: str) -> str:
    """Passa els números d'una cadena de format anglosaxó (1,234.5) a espanyol (1.234,5).
    Només toca els números (regex), de manera que sufixos com '%' o 'p.b.' queden intactes."""
    def _swap(m):
        return m.group(0).replace(",", "\x00").replace(".", ",").replace("\x00", ".")
    return _ES_NUM_RE.sub(_swap, s)

# ========== FONTS DELS INDICADORS ==========
# Una sola font de veritat: el text de cada "Font:" viu aquí i mostra_font() el pinta al final
# de cada pantalla d'indicador. Cap pàgina porta la font escrita a mà. Els noms els ha validat
# l'usuari (vegeu _revisio_calculs/PLA_FONTS_PER_INDICADOR.md).
_FONT_AGENCIA = "Agència de l'Habitatge de Catalunya"
_FONT_INCASOL = "INCASÒL"
_FONT_CIMENT = "Ministeri d'Indústria i Turisme a partir d'OFICEMEN"
_FONT_OFERTA = "Estudi d'Oferta d'Obra Nova a partir de les dades facilitades per Atlas Real Estate Analytics"
FONTS_INDICADORS = {
    "Espanya": {
        "Índex de Preus al Consum (IPC)": "INE",
        "Consum de ciment": _FONT_CIMENT,
        "Tipus d'interès": "Banc d'Espanya",
        "Mercat hipotecari": "INE",
        "Producció": "MIVAU",
        "Compravendes": "INE",
        "Preus": "MIVAU (valor tasat) i INE (índex de preus de l'habitatge)",
        "Sòl": "MIVAU",
        "Províncies": "MIVAU (habitatges iniciats, qualificacions d'HPO, preu de l'habitatge lliure, valor tasat, i transaccions i preu del sòl); INE (compravendes d'habitatge, població i llars)",
    },
    "Catalunya": {
        "Mercat laboral": "EPA (INE) (població ocupada i ocupació del sector de la construcció); IDESCAT a partir de les xifres "
                          "del Departament de Treball (atur registrat) i de l'INSS, règim general (afiliats)",
        "Costos de construcció": "Butlletí Econòmic de la Construcció (BEC)",
        "Consum de Ciment": _FONT_CIMENT,
        "Mercat hipotecari": "INE",
    },
    # Catalunya (sector residencial), Províncies i àmbits, Comarques, Municipis i Districtes.
    "Territori": {"Venda": _FONT_AGENCIA, "Lloguer": _FONT_INCASOL, "Demografia": "INE (població empadronada)"},
    "Municipis": {
        "Altres indicadors": "IDESCAT (població, naixements i matrimonis, base imposable de l'IRPF, IBI, pensionistes, "
                             "parc de vehicles, residus i mercat laboral); Cens 2021 (INE) (llars i parc d'habitatges); "
                             "INE, Atles de Distribució de Renda de les Llars (renda neta per llar)",
    },
    "Districtes": {
        "Demografia i parc d'habitatge": "Cens 2021 (INE); INE, Atles de Distribució de Renda de les Llars (renda neta per llar)",
    },
    "Mapa": {"Renda mitjana de lloguer": _FONT_INCASOL},
    "Estudi d'Oferta": _FONT_OFERTA,
}


def font_compravendes(font):
    """Peu de les compravendes d'Espanya: amb una pestanya de registradors oberta, la font dels gràfics no és la de les targetes i
    taules de dalt."""
    if st.session_state.get("compravendes_apartat_espanya") in (None, "Tipologia"):
        return font
    return f"{font} (compravendes); Col·legi de Registradors (compra estrangera)"


def mostra_font(text):
    """Línia "Font: …" (mateix estil que la resta de notes de l'app) al final d'una pantalla.
    Si no hi ha text, no pinta res: així una pantalla apagada (p. ex. la Fitxa) no en porta."""
    if text:
        st.caption(f"Font: {text}")


# Període que cobreix cada xifra de les targetes de l'any en curs («gen.–set.»). Només es recull dins d'un bloc
# targetes_agrupades(): indicator_year() l'hi deixa i la següent st_metric() se l'emporta.
_MESOS_CURTS = ("gen.", "febr.", "març", "abr.", "maig", "juny", "jul.", "ag.", "set.", "oct.", "nov.", "des.")
_PERIODES_TARGETA = None


def _mesos_amb_dada(taula, variable, year):
    """Mesos de `year` que cobreixen les dades de `variable` a `taula` (mensual, amb "Fecha", o trimestral, amb índex "AAAATn").
    Buit si no n'hi ha cap o si la taula és anual."""
    dades = _subperiodes_any(taula, variable, year, zero_es_dada=_zero_es_dada(variable))
    if dades.empty:
        return set()
    if "Fecha" in taula.columns:
        return {int(d.month) for d in pd.to_datetime(taula.loc[dades.index, "Fecha"])}
    mesos = set()
    for clau in dades.index.astype(str):
        trimestre, data = re.match(r"^\d{4}T([1-4])$", clau), re.match(r"^\d{4}-(\d{2})-\d{2}", clau)
        if trimestre:
            final = 3 * int(trimestre.group(1))
            mesos.update((final - 2, final - 1, final))
        elif data:
            mesos.add(int(data.group(1)))
    return mesos


def _periode_dades(taula, variable, year, un_sol_mes=False, comparable=False):
    """«gen.–set.» segons les dades de `variable` que `taula` té de l'any `year`; si hi falten períodes al mig o al principi,
    només els que hi ha («abr.–juny», «gen.–març i jul.–set.»). Amb `un_sol_mes`, només l'últim mes («set.»), per a les
    comparacions punt a punt; amb `comparable`, només els mesos que també hi són l'any anterior. None si no n'hi ha cap, si la
    taula és anual o si l'any hi és sencer."""
    mesos = _mesos_amb_dada(taula, variable, year)
    if comparable:
        mesos &= _mesos_amb_dada(taula, variable, int(year) - 1)
    mesos = sorted(mesos)
    if not mesos or len(mesos) == 12:
        return None
    if un_sol_mes:
        return _MESOS_CURTS[mesos[-1] - 1]
    trams = []
    for mes in mesos:
        if trams and mes == trams[-1][1] + 1:
            trams[-1][1] = mes
        else:
            trams.append([mes, mes])
    return " i ".join(_MESOS_CURTS[a - 1] if a == b else f"{_MESOS_CURTS[a - 1]}–{_MESOS_CURTS[b - 1]}" for a, b in trams)


def st_metric(label=None, value=None, delta=None, **kwargs):
    """Embolcall de st.metric que mostra els números en format espanyol.
    - cadenes: es converteixen amb _es_num_str (1,234.5 -> 1.234,5)
    - enters/decimals crus: s'afegeix el separador de milers amb punt."""
    if isinstance(value, str):
        # Xarxa de seguretat: cap targeta no ha d'ensenyar mai "nan%" o "inf%" com a
        # valor. Passava a l'IGC quan la seva sèrie s'acabava un mes abans que la de
        # l'IPC i es prenia l'última fila a cebes.
        if re.match(r"^\s*[-+]?(nan|inf|none)\b", value, re.IGNORECASE):
            value = "No disponible"
        else:
            value = _es_num_str(value)
    elif isinstance(value, (int, np.integer)):
        value = f"{int(value):,}".replace(",", ".")
    elif isinstance(value, (float, np.floating)):
        value = _es_num_str(f"{value}")
    if isinstance(delta, str):
        # Els punts de crida construeixen el delta com a f"{indicator_year(...)}%".
        # Hi ha dos casos en què la variació no existeix i la cadena sortia amb un
        # "nan%" o un "inf%" a la targeta:
        #   - 0/0: la sèrie és tota zeros (les unifamiliars de Ciutat Vella, que
        #     no en té cap) -> nan;
        #   - divisió per zero: l'any anterior va ser 0 i el següent no (Ciutat
        #     Vella va passar de 0 habitatges iniciats el 2024 a 71 el 2025) ->
        #     inf. Passa a 16 districtes, 71 territoris i 107 municipis.
        # En tots dos casos val més no ensenyar cap variació: el nivell hi és i la
        # taula anual de sota deixa veure d'on ve.
        if re.match(r"^\s*[-+]?(nan|inf|none)\b", delta, re.IGNORECASE):
            delta = None
        else:
            delta = _es_num_str(delta)
    periode = kwargs.pop("periode", None)   # període de la xifra, quan no surt d'indicator_year()
    if _CAPTURA_TARGETES is not None:
        periodes = dict(_PERIODES_TARGETA or {})
        if _PERIODES_TARGETA is not None:
            _PERIODES_TARGETA.clear()
            if periode:
                periodes["xifra"] = periode
        if value is None or value == "No disponible":
            periodes = {}
        _CAPTURA_TARGETES.append((label, "No disponible" if value is None else value, delta,
                                  kwargs.get("delta_color", "normal"), kwargs.get("help"), periodes))
        return None
    return st.metric(label, value, delta, **kwargs)


# Mentre és una llista, st_metric() no pinta cap caixa: hi deixa (etiqueta, xifra, variació) i targetes_agrupades() ho dibuixa.
_CAPTURA_TARGETES = None

# Quines etiquetes són una part d'un total: (expressió, etiqueta del total, grup amb el nom de la part, porta barra de pes).
# La barra només on les parts sumen el total (recomptes); als preus i a les superfícies no.
_PARTS_TARGETA = [
    (r"^(Habitatges (?:iniciats|acabats)) (plurifamiliars|unifamiliars)$", r"\1", 2, True),
    (r"^(Qualificacions \w+ d'HPO) \((Promotor (?:públic|privat))\)$", r"\1", 2, True),
    (r"^Compravendes d'habitatge (de segona mà|nou)$", "Compravendes d'habitatge total", 1, True),
    (r"^Preus? d'habitatge (de segona mà|nou)( \(.*\))?$", r"Preu d'habitatge total\2", 1, False),
    (r"^Preu de l'habitatge lliure (nou)( \(.*\))$", r"Preu de l'habitatge lliure\2", 1, False),
    (r"^Superfície d'habitatges (de segona mà|nous)( \(.*\))$", r"Superfície mitjana\2", 1, False),
]
_NOMS_PART = {"plurifamiliars": "Plurifamiliars", "unifamiliars": "Unifamiliars", "de segona mà": "Segona mà", "nou": "Habitatge nou",
              "nous": "Habitatge nou", "Promotor públic": "Promotor públic", "Promotor privat": "Promotor privat"}
# Targetes on cada part porta la unitat al costat de la xifra i els seus mesos, encara que coincideixin amb els del total
# (inici de l'etiqueta del total: unitat). La unitat no va al nom de la part, que es pinta en majúscules («€/M²»).
_PARTS_AMB_UNITAT = {"Edifici renda normal": "€/m²"}


def _numero_es(text):
    """El número d'un text en format de l'app ('1.048', '-3,6%', '5,4 %'); None si no n'hi ha cap."""
    m = re.search(r"-?\d[\d.]*(?:,\d+)?", str(text).replace("−", "-"))
    return float(m.group(0).replace(".", "").replace(",", ".")) if m else None


def _periode_targeta(periode):
    return f'<small class="ind-periode">{periode}</small>' if periode else ""


def _pastilla_targeta(delta, color="normal", periode=None):
    """Pastilla de variació d'una targeta. El que no és una variació (p. ex. «45,2% de l'estrangera») surt en gris i sense
    fletxa; amb delta_color="off" (repartiments en punts percentuals) hi ha fletxa però en gris, com a les caixes d'abans."""
    if delta is None:
        return ""
    text = str(delta).strip()
    m = re.match(r"^[+\-−]?\s*(\d[\d.]*(?:,\d+)?)\s*(%|p\.p\.|p\.b\.)?$", text)
    if not m:
        return f'<span class="ot-var ot-igual">{html.escape(text)}{_periode_targeta(periode)}</span>'
    v = _numero_es(text)
    xifra = m.group(1) + (f" {m.group(2)}" if m.group(2) else "")
    classe, fletxa = ("ot-puja", "▲") if v > 0 else (("ot-baixa", "▼") if v < 0 else ("ot-igual", "="))
    if color == "off":
        classe = "ot-igual"
    return f'<span class="ot-var {classe}">{fletxa} {xifra}{_periode_targeta(periode)}</span>'


def _agrupa_per_etiqueta(items):
    """Grups per defecte (total i parts) a partir de les etiquetes: [(posició, total, [(nom, item, barra)])]."""
    grups = []
    for k, item in enumerate(items):
        for expressio, total, grup, barra in _PARTS_TARGETA:
            m = re.match(expressio, item["titol"])
            if m:
                pare = next((g for g in grups if g[1]["titol"] == m.expand(total)), None)
                if pare:
                    pare[2].append((_NOMS_PART[m.group(grup)], item, barra))
                    break
        else:
            grups.append((k, item, []))
    return grups


def _nom_amb_any(nom, part, total):
    """Nom curt d'una part (None: la seva pròpia etiqueta) amb el seu any, quan no és el mateix que el del total de la targeta."""
    if nom is None:
        return part["titol"]
    any_part, any_total = (re.search(r"\((\d{4})\)$", item["titol"]) for item in (part, total))
    return f"{nom} ({any_part.group(1)})" if any_part and any_total and any_part.group(1) != any_total.group(1) else nom


def _agrupa_per_panells(items, panells):
    """Grups definits a PANELLS: (inici de l'etiqueta del total, [(inici de l'etiqueta d'una part, nom)], barra) o, quan el
    total no és cap indicador, un diccionari amb "total", "parts" i "barres". El que no hi surt queda solt: no es perd res."""
    lliures = list(enumerate(items))

    def _treu(inici):
        for i, (k, item) in enumerate(lliures):
            if item["titol"].startswith(inici):
                return lliures.pop(i)
        return None

    grups = []
    for panell in panells:
        if isinstance(panell, dict):
            trobats = [(nom, _treu(inici), panell["barres"]) for inici, nom in panell["parts"]]
            trobats = [(t[1]["titol"] if panell["barres"] == "percentatge" else nom, t[1], b, t[0]) for nom, t, b in trobats if t]
            if trobats:
                total = {"titol": panell["total"][0], "xifra": panell["total"][1], "delta": None, "color": "normal", "ajuda": None}
                grups.append((min(t[3] for t in trobats), total, [t[:3] for t in trobats]))
            continue
        inici_total, parts, barra = panell
        total = _treu(inici_total)
        if not total:
            continue
        trobats = [(nom, _treu(inici), barra) for inici, nom in parts]
        grups.append((total[0], total[1], [(_nom_amb_any(nom, t[1], total[1]), t[1], b) for nom, t, b in trobats if t]))
    grups += [(k, item, []) for k, item in lliures]
    return sorted(grups, key=lambda g: g[0])


def html_targetes(recollides, panells=None):
    """HTML de les targetes: el total sobre terracota i, al costat, cada part amb la seva xifra i variació (i, on les parts
    sumen el total, una barra amb el seu pes). Un indicador sense parts surt sol, tot en terracota."""
    items = [{"titol": " ".join(str(e).replace("*", "").split()), "xifra": x, "delta": d, "color": c, "ajuda": a, "periodes": p}
             for e, x, d, c, a, p in recollides]
    grups = _agrupa_per_etiqueta(items) if panells is None else _agrupa_per_panells(items, panells)

    def _nom(text, ajuda):
        titol = f' title="{html.escape(ajuda, quote=True)}"' if ajuda else ""
        return f'<span class="ind-nom"{titol}>{text}</span>'

    def _periodes(item, total=None):
        """(període de la xifra, període de la variació) que cal ensenyar. El de la variació només si no és el de la xifra, i a
        les parts, cap dels dos si coincideixen amb els del total: com menys text, millor."""
        p, t = item.get("periodes") or {}, (total.get("periodes") or {}) if total else {}
        xifra, variacio = p.get("xifra"), p.get("variacio")
        if variacio == xifra:
            variacio = None
        ref_variacio = t.get("variacio") if t.get("variacio") != t.get("xifra") else None
        if total and xifra == t.get("xifra") and variacio == ref_variacio:
            return None, None
        return xifra, variacio

    def _targeta(total, parts):
        files = ""
        valor_total = _numero_es(total["xifra"])
        graella = any(barra == "graella" for _, _, barra in parts)   # moltes parts sense barra: en tres columnes
        unitat = next((u for inici, u in _PARTS_AMB_UNITAT.items() if total["titol"].startswith(inici)), None)
        for nom, part, barra in parts:
            pes_html = ""
            if barra and barra != "graella":
                v = _numero_es(part["xifra"])
                if barra == "percentatge":
                    pes = v or 0
                else:
                    pes = v / valor_total * 100 if v is not None and valor_total else 0
                pes_html = f'<div class="ind-barra"><i style="width:{min(max(pes, 1.5 if pes > 0 else 0), 100):.1f}%"></i></div>'
            per_xifra, per_var = _periodes(part, None if unitat else total)
            amb_unitat = f' <small class="ind-unitat">{unitat}</small>' if unitat and _numero_es(part["xifra"]) is not None else ""
            files += (f'<div class="ind-part">{_nom(nom, part["ajuda"])}<b>{part["xifra"]}{amb_unitat}{_periode_targeta(per_xifra)}</b>'
                      f'{_pastilla_targeta(part["delta"], part["color"], per_var)}{pes_html}</div>')
        per_xifra, per_var = _periodes(total)
        return (f'<div class="ind-targeta{"" if files else " ind-sola"}"><div class="ind-total">{_nom(total["titol"], total["ajuda"])}'
                + (f'<span class="ind-xifra">{total["xifra"]}{_periode_targeta(per_xifra)}</span>' if total["xifra"] != "" else "")
                + f'{_pastilla_targeta(total["delta"], total["color"], per_var)}</div>'
                + (f'<div class="ind-parts{" ind-graella" if graella else ""}">{files}</div>' if files else "") + "</div>")

    # Les targetes soltes van en files de fins a quatre i les que tenen parts, de dues en dues. Cada tipus va junt (no
    # intercalats, que deixaria files mig buides), començant pel de la primera targeta.
    blocs = [(solta, [_targeta(total, parts) for _, total, parts in grups if (not parts) == solta]) for solta in (True, False)]
    if grups and grups[0][2]:
        blocs.reverse()
    blocs = [(solta, targetes) for solta, targetes in blocs if targetes]
    sortida = ""
    for solta, targetes in blocs:
        classe = "ind-grup" + (" ind-soles" if solta else "") + (" ind-una" if len(targetes) == 1 else "")
        sortida += f'<div class="{classe}">{"".join(targetes)}</div>'
    return sortida


@contextlib.contextmanager
def targetes_agrupades(panells=None):
    """Dins d'aquest bloc, les crides a st_metric() es recullen i en sortir es pinten com a targetes agrupades (segons les
    etiquetes o segons `panells`). El codi de dins (columnes incloses) es dibuixa en un forat que després se substitueix."""
    global _CAPTURA_TARGETES, _PERIODES_TARGETA
    forat = st.empty()
    _CAPTURA_TARGETES = []
    _PERIODES_TARGETA = {}
    try:
        with forat.container():
            yield
        recollides = _CAPTURA_TARGETES
    finally:
        _CAPTURA_TARGETES = None
        _PERIODES_TARGETA = None
    forat.markdown(html_targetes(recollides, panells), unsafe_allow_html=True)


# Com s'agrupen les targetes quan l'etiqueta no ho diu sola. Cada línia: (total, [(part, nom que es mostra)], barra de pes).
# Sòl (Espanya). Trams de mida del municipi de les sèries del MIVAU: (codi, nom a les taules, nom curt a la targeta i als gràfics).
_SOL_MIDES = (("m1", "menys de 1.000 hab.", "< 1.000 hab."), ("m2", "1.000 a 5.000 hab.", "1.000–5.000 hab."),
              ("m3", "5.000 a 10.000 hab.", "5.000–10.000 hab."), ("m4", "10.000 a 50.000 hab.", "10.000–50.000 hab."),
              ("m5", "més de 50.000 hab.", "> 50.000 hab."))
# (prefix de la sèrie, nom del total, nom curt amb què comencen les seves parts: «Valor: persona física»).
_SOL_OPERACIONS = (("trsol", "Transaccions de sòl", "Transaccions"), ("vsol", "Valor de les transaccions (milers €)", "Valor"),
                   ("supsol", "Superfície transmesa (milers m²)", "Superfície transmesa"))
_SOL_COMPRADORS = (("pf", "Persona física"), ("pj", "Persona jurídica"))
_SOL_PREU = "Preu mitjà del sòl (€/m²)"


PANELLS = {
    "sol": [(nom, [(f"{curt}: {c.lower()}", c) for _, c in _SOL_COMPRADORS], True) for _, nom, curt in _SOL_OPERACIONS]
           + [(_SOL_PREU, [(f"Preu: {llarg}", curt) for _, llarg, curt in _SOL_MIDES], "graella")],
    "ipc": [("Inflació (", [("Inflació subjacent", "Inflació subjacent"), ("Índex de Garantia", "Índex de Garantia de Competitivitat"),
                            ("Índex de Referència", "Índex de Referència d'Actualització de Rendes")], False)],
    "euribor": [("Euríbor a 1 any", [("Euríbor a 3 mesos", "Euríbor a 3 mesos"), ("Euríbor a 6 mesos", "Euríbor a 6 mesos"),
                                     ("Tipus d'interès d'hipoteques", "Tipus d'interès d'hipoteques")], False)],
    "hipo_tipus": [("Tipus d'interès total", [("Tipus d'interès fix", "Tipus fix"), ("Tipus d'interès variable", "Tipus variable")], False)],
    "treball": [("Total població ocupada", [("Ocupació del sector", "Ocupació a la construcció (milers)"),
                                            ("Atur registrat", "Atur registrat a la construcció"),
                                            ("Afiliats", "Afiliats a la construcció")], False)],
    "costos": [("Edifici renda normal", [("Unifamiliar", "Unifamiliar de dues plantes entre mitjaneres"), ("Nau industrial", "Nau industrial"),
                                         ("Edifici d’oficines", "Edifici d’oficines entre mitjaneres")], False)],
    "demografia": [("Població", [("Creixement anual", "Creixement anual (persones)"), ("Creixement acumulat", None)], False),
                   ("Població estrangera (% del total)", [("Població estrangera", "Persones"), ("Principal zona", "Principal zona d'origen")], False)],
    "provincia_es": [("Compravendes totals", [("Compravendes d'obra nova", "Obra nova"), ("Compravendes de segona mà", "Segona mà")], True)],
    "demografia_municipi": [("Població total", [("Població 25–34", "25–34 anys (% sobre el total)"), ("Població 35–44", "35–44 anys (% sobre el total)")], False),
                            ("Grandària mitjana de la llar", [("Grandària de la llar més freqüent", "Grandària més freqüent")], False),
                            ("Proporció de població estrangera", [("Proporció de població nacional", "Població nacional")], False),
                            ("Nombre de naixements", [("Naixements sobre població", "Sobre la població")], False),
                            ("Nombre de matrimonis", [("Matrimonis sobre població", "Sobre la població")], False)],
    "economia": [("Renda neta per llar", [("Base imposable", "Base imposable mitjana de l’IRPF (€)")], False)],
    "llars_districte": [("Grandària mitjana de la llar", [("Grandària de la llar més freqüent", "Grandària més freqüent")], False),
                        ("Proporció de població estrangera", [("Proporció de població nacional", "Població nacional")], False)],
    "parc": [("Proporció d'habitatges principals", [("Proporció d'habitatges no principals", "No principals")], False),
             ("Proporció d'habitatges en propietat", [("Proporció d'habitatges en lloguer", "En lloguer")], False)],
    "treball_municipi": [("Afiliats a la Seguretat Social – Total",
                          [("Afiliats a la Seguretat Social – Agricultura", "Agricultura"), ("Afiliats a la Seguretat Social – Construcció", "Construcció"),
                           ("Afiliats a la Seguretat Social – Indústria", "Indústria"), ("Afiliats a la Seguretat Social – Serveis", "Serveis")], True),
                         ("Població activa", [("Població ocupada", "Ocupada"), ("Població desocupada", "Desocupada")], True)],
}


def taula_html_es(df, precision=1) -> str:
    """HTML d'una taula (DataFrame) amb números en format espanyol (per a taules que
    no passen per format_dataframes, com les mensuals).
    na_rep pel mateix motiu que a format_dataframes(): sense això, els mesos sense
    dada sortien com a "nan" (p. ex. l'IRAV, que no arrenca fins al novembre del
    2024, a les taules dels anys anteriors)."""
    return df.style.format(thousands=".", decimal=",", precision=precision, na_rep="—").to_html()

# ========== ÍNDICES / PERIODOS / FILTROS ==========
def _flatten_period_token(token) -> str:
    if isinstance(token, str):
        s = token.upper().replace("Q", "T")
        if "T" in s:
            return s if s.startswith("T") else ("T" + s.split("T")[-1])
        if s.isdigit():
            return f"T{int(s)}"
        return s
    if isinstance(token, (int, np.integer)):
        return f"T{int(token)}"
    return str(token)

def _flatten_period_index(idx: Iterable) -> list:
    if isinstance(idx, pd.MultiIndex) and len(idx.levels) == 2:
        out = []
        for (y, t) in idx:
            try:
                y_str = str(int(y))
            except Exception:
                y_str = str(y)
            t_str = _flatten_period_token(t)
            out.append(f"{y_str}{t_str if t_str else ''}")
        return out

    if isinstance(idx, pd.DatetimeIndex):
        try:
            periods = idx.to_period("Q")
            return [f"{p.year}T{p.quarter}" for p in periods]
        except Exception:
            return [str(d.year) for d in idx]

    return [str(x) for x in idx]

def _infer_year_from_label(label: str) -> Optional[int]:
    try:
        return int(str(label)[:4])
    except Exception:
        return None

def _filter_df_by_year(df: pd.DataFrame, start_year: int = SERIES_START_YEAR) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    data = df.copy()
    if isinstance(data.index, pd.DatetimeIndex):
        return data[data.index.year >= start_year]
    if isinstance(data.index, pd.MultiIndex) and data.index.nlevels >= 1:
        try:
            years = data.index.get_level_values(0).astype(int)
            return data[years >= start_year]
        except Exception:
            pass
    try:
        idx_str = [str(i) for i in data.index]
        mask = []
        for lab in idx_str:
            y = _infer_year_from_label(lab)
            mask.append((y is None) or (y >= start_year))
        return data[np.array(mask)]
    except Exception:
        return data

# ========== MATPLOTLIB HELPERS ==========
def _mpl_base(figsize=(13, 6), dpi=190):
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor(CSS_COLORS["bg"])
    ax.set_facecolor(CSS_COLORS["bg"])
    ax.tick_params(colors=CSS_COLORS["text"], labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#dddddd")
    return fig, ax

def _tune_axes(ax, max_xticks=6, force_all_xticks=False):
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(FuncFormatter(_format_thousands))
    ax.grid(False)
    if not force_all_xticks:
        xs = ax.get_xticks()
        if len(xs) > max_xticks and max_xticks > 0:
            step = max(1, len(xs) // max_xticks)
            try:
                ax.set_xticks(xs[::step])
            except Exception:
                pass
    for label in ax.get_xticklabels():
        label.set_color(CSS_COLORS["text"])
        label.set_fontsize(9)
    for label in ax.get_yticklabels():
        label.set_color(CSS_COLORS["text"])
        label.set_fontsize(9)

def _annotate_last(ax, x_labels: list, y: np.ndarray):
    try:
        if len(y) == 0 or np.all(np.isnan(y)):
            return
        ax.annotate(
            f"{y[-1]:,.0f}".replace(",", "."),
            xy=(len(x_labels) - 1, y[-1]),
            xytext=(5, 0),
            textcoords="offset points",
            fontsize=8,
            color=CSS_COLORS["text"]
        )
    except Exception:
        pass

def mpl_line(df: pd.DataFrame, cols: list, title: str, ylab: str,
             xlab: str = "Període", start_year: int = SERIES_START_YEAR,
             palette: Optional[List[str]] = None,
             force_all_xticks: bool = False) -> bytes:
    data = _filter_df_by_year(df, start_year=start_year).replace([np.inf, -np.inf], np.nan)
    fig, ax = _mpl_base()
    sel = [c for c in cols if c in data.columns]
    if palette is None:
        palette = colors_series(sel)
    x_labels = _flatten_period_index(data.index)

    plotted = False
    for i, c in enumerate(sel):
        y = pd.to_numeric(data[c], errors="coerce").values
        ax.plot(x_labels, y, label=c, linewidth=1.8, color=palette[i % len(palette)])
        _annotate_last(ax, x_labels, y)
        plotted = True

    ax.set_ylabel(ylab, color=CSS_COLORS["text"])
    ax.set_xlabel(xlab, color=CSS_COLORS["text"])
    ax.grid(False)
    if plotted:
        ax.legend(
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=3
    )
    _tune_axes(ax, max_xticks=6, force_all_xticks=force_all_xticks)
    return _mpl_finish(fig)

def mpl_bar(df: pd.DataFrame, cols: list, title: str, ylab: str,
            start_year: int = SERIES_START_YEAR,
            palette: Optional[List[str]] = None,
            force_all_xticks: bool = False) -> bytes:
    data = _filter_df_by_year(df.copy(), start_year=start_year).replace([np.inf, -np.inf], np.nan)
    fig, ax = _mpl_base()
    sel = [c for c in cols if c in data.columns]
    if palette is None:
        palette = colors_series(sel)
    x_labels = _flatten_period_index(data.index)
    n = len(sel)
    if n == 0 or len(x_labels) == 0:
        return _mpl_finish(fig)

    width = 0.8 / n
    x_idx = np.arange(len(x_labels))
    cur = 0
    for i, c in enumerate(sel):
        y = pd.to_numeric(data[c], errors="coerce").values
        offs = x_idx + cur * width
        bars = ax.bar(
            offs, y, width=width, label=c,
            color=palette[i % len(palette)],
            edgecolor="white", linewidth=0.3
        )
        # Etiqueta de valor en cada barra: amb 3+ sèries agrupades les barres són
        # estretes i els números horitzontals de barres veïnes se solapen, per això
        # es roten en vertical i es redueix una mica la mida en aquest cas.
        label_rotation = 90 if n >= 3 else 0
        label_fontsize = 7 if n >= 3 else 8
        for bar in bars:
            height = bar.get_height()
            if not np.isnan(height):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height,
                    f"{height:,.0f}".replace(",", "."),
                    ha="center", va="bottom", fontsize=label_fontsize, color=CSS_COLORS["text"],
                    rotation=label_rotation
                )
        cur += 1

    ax.set_xticks(x_idx + (n - 1) * width / 2)
    ax.set_xticklabels(x_labels, rotation=0)
    ax.set_ylabel(ylab, color=CSS_COLORS["text"])
    ax.grid(False)
    if n > 1:  # leyenda solo si hay >1 serie
        ax.legend(
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=3
    )
    _tune_axes(ax, max_xticks=6, force_all_xticks=force_all_xticks)
    return _mpl_finish(fig)

def mpl_area(df: pd.DataFrame, cols: List[str], title: str, ylab: str,
             xlab: str = "Període", start_year: int = SERIES_START_YEAR,
             palette: Optional[List[str]] = None,
             force_all_xticks: bool = False) -> bytes:
    data = _filter_df_by_year(df, start_year=start_year).replace([np.inf, -np.inf], np.nan)
    fig, ax = _mpl_base()
    sel = [c for c in cols if c in data.columns]
    if palette is None:
        palette = colors_series(sel)   # els mateixos colors que a la pantalla
    x_labels = _flatten_period_index(data.index)
    if sel:
        ys = [pd.to_numeric(data[c], errors="coerce").values for c in sel]
        ax.stackplot(x_labels, ys, labels=sel, colors=[palette[i % len(palette)] for i in range(len(sel))], alpha=0.95)

    ax.set_ylabel(ylab, color=CSS_COLORS["text"])
    ax.set_xlabel(xlab, color=CSS_COLORS["text"])
    ax.grid(False)
    if sel:
        ax.legend(
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=3
    )
    _tune_axes(ax, max_xticks=6, force_all_xticks=force_all_xticks)
    return _mpl_finish(fig)

def mpl_dual_line(df: pd.DataFrame, left_col: str, right_col: str,
                  left_label: str, right_label: str,
                  left_ylab: str, right_ylab: str,
                  start_year: int = SERIES_START_YEAR,
                  left_color: str = COLOR_TERRACOTA,
                  right_color: str = COLOR_BLAU,
                  force_all_xticks: bool = False) -> bytes:
    data = _filter_df_by_year(df, start_year=start_year).replace([np.inf, -np.inf], np.nan)
    fig, ax1 = _mpl_base()
    x_labels = _flatten_period_index(data.index)

    y1 = pd.to_numeric(data.get(left_col, pd.Series(index=data.index)), errors="coerce").values
    y2 = pd.to_numeric(data.get(right_col, pd.Series(index=data.index)), errors="coerce").values

    ax1.plot(x_labels, y1, label=left_label, color=left_color, linewidth=1.8)
    _annotate_last(ax1, x_labels, y1)
    ax1.set_ylabel(left_ylab, color=CSS_COLORS["text"])

    ax2 = ax1.twinx()
    ax2.plot(x_labels, y2, label=right_label, color=right_color, linewidth=1.8, linestyle="--")
    ax2.set_ylabel(right_ylab, color=CSS_COLORS["text"])

    ax1.set_xlabel("Període", color=CSS_COLORS["text"])
    ax1.grid(False)
    _tune_axes(ax1, max_xticks=6, force_all_xticks=force_all_xticks)

    lines, labels = [], []
    for a in (ax1, ax2):
        ln, lb = a.get_legend_handles_labels()
        lines.extend(ln); labels.extend(lb)
    ax1.legend(lines, labels, frameon=False, fontsize=9, loc="upper left", ncol=2)

    return _mpl_finish(fig)

def mpl_dual_bar(df: pd.DataFrame, left_col: str, right_col: str,
                 left_label: str, right_label: str,
                 left_ylab: str, right_ylab: str,
                 start_year: int = SERIES_START_YEAR,
                 left_color: str = COLOR_TERRACOTA,
                 right_color: str = COLOR_BLAU,
                 force_all_xticks: bool = True) -> bytes:
    data = _filter_df_by_year(df, start_year=start_year).replace([np.inf, -np.inf], np.nan)
    fig, ax1 = _mpl_base()
    x_labels = _flatten_period_index(data.index)
    x_idx = np.arange(len(x_labels))

    y1 = pd.to_numeric(data.get(left_col, pd.Series(index=data.index)), errors="coerce").values
    y2 = pd.to_numeric(data.get(right_col, pd.Series(index=data.index)), errors="coerce").values

    ax1.bar(x_idx, y1, color=left_color, width=0.6, label=left_label, alpha=0.9, edgecolor="white", linewidth=0.3)
    ax1.set_ylabel(left_ylab, color=CSS_COLORS["text"])
    ax1.set_xticks(x_idx); ax1.set_xticklabels(x_labels)
    _tune_axes(ax1, max_xticks=6, force_all_xticks=force_all_xticks)

    ax2 = ax1.twinx()
    ax2.plot(x_labels, y2, label=right_label, color=right_color, linewidth=1.8, linestyle="--")
    ax2.set_ylabel(right_ylab, color=CSS_COLORS["text"])

    lines, labels = [], []
    for a in (ax1, ax2):
        ln, lb = a.get_legend_handles_labels()
        lines.extend(ln); labels.extend(lb)
    ax1.legend(lines, labels, frameon=False, fontsize=9, loc="upper left", ncol=2)

    return _mpl_finish(fig)

# ========== TABLAS ==========
def _hex_to_rl(hexstr: str):
    return rl_colors.HexColor(hexstr)

def _maybe_flatten_index_and_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    try:
        out.index = _flatten_period_index(out.index)
    except Exception:
        pass
    if isinstance(out.columns, pd.MultiIndex):
        new_cols = []
        for tpl in out.columns:
            lab = " ".join([str(x) for x in tpl if (x is not None and str(x) != "")])
            new_cols.append(lab)
        out.columns = new_cols
    return out

def _styled_table_from_df(df, max_rows: Optional[int] = None) -> Table:
    """Taula del PDF. NO es retallen columnes: abans es quedava amb les 12
    primeres, que són les MÉS ANTIGUES, i com que les taules trimestrals de la
    fitxa comencen el 2023 i ja arriben al 2026T1 (13 columnes), el trimestre més
    recent desapareixia del PDF sense cap avís en 209 dels 212 municipis amb dada
    -- mentre que a la web sí que es veia. La pàgina és de 33,87 cm amb marges
    d'1,75, o sigui 30,37 cm útils: amb 14 columnes toquen a 2,17 cm cadascuna i
    hi caben de sobra; per si de cas, a partir de 12 columnes s'acota el cos de
    lletra i el coixí lateral en lloc de retallar res."""
    if isinstance(df, str) and "<table" in df.lower():
        try:
            lst = pd.read_html(df)
            if lst: df = lst[0]
        except Exception:
            pass
    if hasattr(df, "data"):
        try:
            df = df.data
        except Exception:
            pass

    df = _maybe_flatten_index_and_cols(pd.DataFrame(df))
    df = df.replace([np.inf, -np.inf], np.nan)
    df = _format_df_thousands(df)


    if max_rows is not None:
        df = df.iloc[:max_rows, :]

    data = [[""] + [str(c) for c in df.columns]]
    for idx, row in df.iterrows():
        data.append([str(idx)] + [str(v) for v in row.values])

    tbl = Table(data, repeatRows=1)
    # Taules amples: menys cos de lletra i menys coixí lateral, en lloc de tallar.
    n_col = len(data[0])
    cos_cap, cos_cos, coixi = (10, 9, 7) if n_col <= 12 else ((8.5, 7.5, 4) if n_col <= 16 else (7.5, 6.5, 3))

    # L'ample extra només s'aplica a taules amb poques columnes (fins a 6, incloent
    # la d'etiquetes): en una taula petita queda més "plena" i estètica, però en
    # taules amples (p.ex. comparativa amb diversos municipis en paral·lel) sumar-hi
    # un 15% feia que es sortissin dels marges de la pàgina (detectat 2026-08-14,
    # pàg. 6 i 35 de l'informe de mercat). Sense aquest ample extra, les taules
    # amples es queden amb el seu ample natural, que sí que cap.
    if len(data[0]) <= 6:
        try:
            total_width = 1.15  # 15% más ancha
            tbl._argW = [w * total_width if w else None for w in tbl._argW]
        except Exception:
            pass

    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), _hex_to_rl(CSS_COLORS["primary"])),
        ('TEXTCOLOR', (0,0), (-1,0), rl_colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), cos_cap),
        ('ALIGN', (0,0), (-1,0), 'CENTER'),
        ('FONTSIZE', (0,1), (-1,-1), cos_cos),
        ('TEXTCOLOR', (0,1), (-1,-1), _hex_to_rl(CSS_COLORS["text"])),
        ('ALIGN', (0,1), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('GRID', (0,0), (-1,-1), 0.4, _hex_to_rl(CSS_COLORS["bg"])),
        ('LINEBELOW', (0,0), (-1,0), 1, _hex_to_rl(CSS_COLORS["brand_dark"])),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [_hex_to_rl(CSS_COLORS["bg"]), _hex_to_rl(CSS_COLORS["accent"])]),
        ('LEFTPADDING', (0,0), (-1,-1), coixi),
        ('RIGHTPADDING', (0,0), (-1,-1), coixi),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
    ]))
    return tbl

def _header_footer_cover(canvas, doc):
    """
    Cabecera/pie per a la portada: sense logo superior dret ni text de fonts,
    però amb la mateixa franja de color inferior que la resta de pàgines per
    donar continuïtat de marca amb la resta de l'informe.
    """
    canvas.saveState()
    W, H = doc.pagesize
    # Fondo igual que el resto para mantener consistencia
    canvas.setFillColor(_hex_to_rl(CSS_COLORS["bg"]))
    canvas.rect(0, 0, W, H, stroke=0, fill=1)
    # Franges de marca (superior i inferior), com a un separador de coberta editorial.
    canvas.setFillColor(_hex_to_rl(CSS_COLORS["primary"]))
    canvas.rect(0, 0, W, 0.35*cm, stroke=0, fill=1)
    canvas.setFillColor(_hex_to_rl(CSS_COLORS["brand_dark"]))
    canvas.rect(0, H - 0.35*cm, W, 0.35*cm, stroke=0, fill=1)
    canvas.restoreState()





def _header_footer_normal(canvas, doc):
    canvas.saveState()

    W, H = doc.pagesize
    margin_x = 1.2*cm
    footer_h = 1.35*cm
    bar_h    = 0.25*cm
    y0       = 0
    y_text   = y0 + bar_h + 0.55*cm

    # Fons
    canvas.setFillColor(_hex_to_rl(CSS_COLORS["bg"]))
    canvas.rect(0, 0, W, H, stroke=0, fill=1)

    # Franja inferior
    canvas.setFillColor(_hex_to_rl(CSS_COLORS["primary"]))
    canvas.rect(0, y0, W, bar_h, stroke=0, fill=1)

    # Línia divisòria
    canvas.setStrokeColor(_hex_to_rl(CSS_COLORS["accent"]))
    canvas.setLineWidth(0.6)
    canvas.line(margin_x, y0 + bar_h + 0.35*cm, W - margin_x, y0 + bar_h + 0.35*cm)

    # Colors/textos
    txt_color  = _hex_to_rl(CSS_COLORS["text"])
    link_color = _hex_to_rl(CSS_COLORS["primary"])

    # Esquerra: fonts
    canvas.setFillColor(txt_color)
    canvas.setFont("Helvetica-Oblique", 9)
    left_text = "Font de les dades: APCE, Agència de l'Habitatge de Catalunya, INCASÒL, INE, IDESCAT."
    canvas.drawString(margin_x, y_text, left_text)

    # Centre: web clicable
    center_text = "www.apcebcn.cat"
    canvas.setFont("Helvetica-Bold", 9)
    tw_center = canvas.stringWidth(center_text, "Helvetica-Bold", 9)
    cx = W/2 - tw_center/2
    canvas.setFillColor(link_color)
    canvas.drawString(cx, y_text, center_text)
    try:
        canvas.linkURL("https://apcebcn.cat/", (cx, y_text-1, cx+tw_center, y_text+10), relative=0, thickness=0)
    except Exception:
        pass

    # Dreta: badge només amb número de pàgina, mida i amplada adaptativa
    page_text = str(doc.page)
    font_name = "Helvetica-Bold"
    font_size = 13  # número més gran
    canvas.setFont(font_name, font_size)

    # Amplada del text (punts)
    tw = canvas.stringWidth(page_text, font_name, font_size)

    # Padding en punts (adaptatius)
    pad_x = 8   # ~2.8 mm
    pad_y = 4   # ~1.4 mm

    badge_w = tw + 2*pad_x
    badge_h = font_size + 2*pad_y  # suficient per encabir l’altura del text

    bx = W - margin_x - badge_w
    # Vertical: alineem amb la línia base del text central
    by = y_text - (badge_h - font_size)/2 - 1

    # Pastilla arrodonida
    canvas.setFillColor(_hex_to_rl(CSS_COLORS["accent"]))
    try:
        canvas.roundRect(bx, by, badge_w, badge_h, 6, stroke=0, fill=1)
    except Exception:
        canvas.rect(bx, by, badge_w, badge_h, stroke=0, fill=1)

    # Número centrat
    canvas.setFillColor(txt_color)
    tx = bx + (badge_w - tw)/2
    ty = by + (badge_h - font_size)/2 - 1  # petit ajust òptic
    canvas.drawString(tx, ty, page_text)

    canvas.restoreState()


def _header_footer_minimal(canvas, doc):
    # Solo fondo, sin logo ni número ni fuente
    canvas.saveState()
    canvas.setFillColor(_hex_to_rl(CSS_COLORS["bg"]))
    canvas.rect(0, 0, doc.pagesize[0], doc.pagesize[1], stroke=0, fill=1)
    canvas.restoreState()

# ---- Targetes d'indicadors de l'informe del municipi, agrupades per temes ---------------------------------------------
# Ordre dels grups: primer el mercat (el més propi de l'APCE) i després el perfil del municipi. Cada regla és una funció del
# text base de l'etiqueta (en minúscules i sense l'any final "(2026)"): la primera que s'acompleix decideix el grup. Una etiqueta
# que no encaixi en cap va a "Altres indicadors" (no hauria de passar: ho comprova l'auditoria del PDF).
GRUPS_KPI = [
    ("Producció d'habitatge", lambda b: b.startswith(("habitatges iniciats", "iniciats ", "acabats ", "qualificacions "))
        or (b.startswith("habitatges acabats") and "10 anys" not in b)),
    ("Compravendes", lambda b: b.startswith("compravendes")),
    ("Preus i superfície", lambda b: b.startswith("preu €/m²") or (b.startswith("superfície mitjana") and "construït" in b)),
    ("Lloguer", lambda b: b.startswith(("contractes de lloguer", "renda mitjana lloguer", "esforç de lloguer"))),
    ("Esforç i accessibilitat", lambda b: b.startswith("esforç de compra")),
    ("Oferta i saldo d'obra nova", lambda b: b.startswith(("habitatges nous en oferta", "saldo d'obra nova")) or "10 anys" in b),
    ("Parc d'habitatge (Cens 2021)", lambda b: b.startswith(("habitatges en propietat", "habitatges principals", "habitatges no principals",
        "habitatges en lloguer", "edat mitjana habitatges", "superfície mitjana (m²)", "població amb educació superior"))),
    ("Mobilitat residencial", lambda b: b.startswith(("immigració", "emigració"))),
    ("Mercat laboral", lambda b: b.startswith(("afiliats a la seguretat social", "atur registrat", "població activa", "població ocupada",
        "població desocupada", "població inactiva"))),
    ("Economia i renda", lambda b: b.startswith(("renda neta", "base imposable", "nombre de pensionistes", "parc total de vehicles", "residus municipals"))),
    ("Demografia", lambda b: b.startswith(("població", "nombre de naixements", "naixements", "nombre de matrimonis", "nupcialitat",
        "grandària"))),
]


# Ordre de les targetes dins d'alguns grups (prefixos del text base; les que no hi surten van al final, en l'ordre d'arribada).
ORDRE_DINS_GRUP = {
    "Oferta i saldo d'obra nova": ["habitatges nous en oferta", "habitatges nous en oferta per", "habitatges nous en oferta (var", "habitatges acabats",
                                   "saldo d'obra nova (% de la", "saldo d'obra nova (% dels"],
    "Lloguer": ["contractes de lloguer", "contractes de lloguer (%", "renda mitjana lloguer", "esforç de lloguer"],
    "Mercat laboral": ["afiliats a la seguretat social – total", "afiliats a la seguretat social – agricultura", "afiliats a la seguretat social – indústria",
                       "afiliats a la seguretat social – construcció", "afiliats a la seguretat social – serveis", "atur registrat –", "atur registrat (",
                       "població activa", "població ocupada", "població desocupada", "població inactiva"],
    "Economia i renda": ["renda neta per llar", "renda neta per persona", "base imposable", "nombre de pensionistes", "parc total de vehicles", "residus municipals"],
    "Demografia": ["població (últim any)", "població nacional", "població estrangera", "població 25–34", "població 35–44", "nombre de naixements", "naixements (",
                   "nombre de matrimonis", "nupcialitat", "grandària de la llar més", "grandària mitjana"],
}


def agrupa_kpis(kpis):
    """[(nom del grup, [(etiqueta, valor, variació), ...]), ...] segons GRUPS_KPI, mantenint l'ordre d'arribada dins de
    cada grup i sense cap grup buit."""
    grups = {nom: [] for nom, _ in GRUPS_KPI}
    grups["Altres indicadors"] = []
    for k in kpis:
        base = re.sub(r"\s*\((?:19|20)\d{2}\)\s*$", "", str(k[0]).strip().lower())
        nom = next((n for n, regla in GRUPS_KPI if regla(base)), "Altres indicadors")
        grups[nom].append(k)
    def _ordre(nom, k):
        base = re.sub(r"\s*\((?:19|20)\d{2}\)\s*$", "", str(k[0]).strip().lower())
        pref = ORDRE_DINS_GRUP.get(nom, [])
        # el prefix més llarg que coincideix (així "habitatges nous en oferta per 1.000 hab." no cau al prefix més curt)
        coincidencies = [(len(p), i) for i, p in enumerate(pref) if base.startswith(p)]
        return max(coincidencies)[1] if coincidencies else len(pref)
    return [(n, sorted(v, key=lambda k: _ordre(n, k))) for n, v in grups.items() if v]


def build_location_pdf_ordered(
    location_name: str,
    kpis: List[Tuple[str, str, Optional[str]]],
    sections: List[Tuple[str, List[Tuple[str, object]]]],  # [(titulo_seccion, [("table", (titulo, df)) o ("fig", (titulo, png_bytes)) o ("text", parrafo) o ("pagebreak", None), ...])]
) -> bytes:
    buffer = io.BytesIO()
    doc = BaseDocTemplate(
        buffer,
        pagesize=PDF_PAGE_SIZE,
        rightMargin=1.75 * cm,
        leftMargin=1.75 * cm,
        topMargin=2.5 * cm,
        bottomMargin=1.75 * cm
    )

    # === Crear el frame común ===
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id='frame')

    # === Añadir las tres plantillas de página ===
    tpl_cover   = PageTemplate(id='Cover',   frames=frame, onPage=_header_footer_cover)
    tpl_normal  = PageTemplate(id='Normal',  frames=frame, onPage=_header_footer_normal)
    tpl_minimal = PageTemplate(id='Minimal', frames=frame, onPage=_header_footer_minimal)
    doc.addPageTemplates([tpl_cover, tpl_normal, tpl_minimal])
    doc.title = f"Informe de mercat residencial (APCE) — {location_name}"
    doc.author = "APCE CATALUNYA"

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleBrand", parent=styles["Title"], fontSize=18,
                              textColor=_hex_to_rl(CSS_COLORS["brand_dark"])))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], fontSize=14,
                              textColor=_hex_to_rl(CSS_COLORS["brand_dark"]), spaceAfter=6))
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=9,
                              textColor=_hex_to_rl(CSS_COLORS["text"])))
    styles.add(ParagraphStyle(name="KPI", parent=styles["BodyText"], fontSize=14, leading=17,
                              textColor=_hex_to_rl(CSS_COLORS["text"])))
    # Targeta de KPI en dues línies (etiqueta petita a sobre, valor destacat a sota),
    # centrada, per a la graella de KPIs de 3 columnes de la portada de dades.
    styles.add(ParagraphStyle(name="KPICard", parent=styles["BodyText"], fontSize=11,
                              leading=14, alignment=1, spaceBefore=0, spaceAfter=0,
                              textColor=_hex_to_rl(CSS_COLORS["text"])))
    styles.add(ParagraphStyle(
        name="SectionBand", parent=styles["Heading2"], fontSize=14, leading=16,
        textColor=_hex_to_rl("#ffffff"), backColor=_hex_to_rl(CSS_COLORS["primary"]),
        leftIndent=0, rightIndent=0, spaceBefore=8, spaceAfter=6, alignment=0
    ))
    styles.add(ParagraphStyle(
        name="KPIBand", parent=styles["Heading2"], fontSize=11, leading=13,
        textColor=_hex_to_rl("#ffffff"), backColor=_hex_to_rl(CSS_COLORS["primary"]),
        leftIndent=0, rightIndent=0, spaceBefore=7, spaceAfter=4, alignment=0, borderPadding=(2, 6, 2, 6)
    ))
    story = []



    def append_cover_page(story, styles, location_name, logo_path=LOGO_APCE):
        story.append(Spacer(1, 2 * cm))  # margen superior

        # Logo grande centrado
        try:
            logo = RLImage(logo_path, width=10 * cm, height=5 * cm)
            logo.hAlign = 'CENTER'
            story.append(logo)
        except Exception:
            story.append(Spacer(1, 6 * cm))

        story.append(Spacer(1, 1.0 * cm))

        # Título principal
        story.append(Paragraph(
            "INFORME DE MERCAT RESIDENCIAL",
            ParagraphStyle(
                "CoverTitle",
                parent=styles["Title"],
                fontSize=28,
                leading=32,
                alignment=1,  # centrado
                textColor=_hex_to_rl(CSS_COLORS["brand_dark"]),
                spaceAfter=12
            )
        ))

        # Subtítulo con nombre del municipio
        story.append(Paragraph(
            f"<b>{location_name.upper()}</b>",
            ParagraphStyle(
                "CoverSub",
                parent=styles["BodyText"],
                fontSize=20,
                alignment=1,
                textColor=_hex_to_rl(CSS_COLORS["primary"]),
                spaceAfter=20
            )
        ))

        # Línea divisoria fina (opcional)
        story.append(Spacer(1, 0.3 * cm))
        tbl = Table([[""]], colWidths=[16 * cm], rowHeights=[0.05 * cm])
        tbl.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), _hex_to_rl("#e0e0e0")),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 0.8 * cm))

        # Texto de autoría
        story.append(Paragraph(
            "Elaborat per <b>APCE Catalunya</b>",
            ParagraphStyle(
                "CoverMeta",
                parent=styles["BodyText"],
                alignment=1,
                fontSize=12,
                textColor=_hex_to_rl(CSS_COLORS["text"]),
                spaceAfter=6
            )
        ))

        # Fecha de generación
        story.append(Paragraph(
            f"Data de generació de l'informe: {datetime.now():%d/%m/%Y}",
            ParagraphStyle(
                "CoverMeta2",
                parent=styles["BodyText"],
                alignment=1,
                fontSize=11,
                textColor=_hex_to_rl("#777777")
            )
        ))

        # Empujar hacia el final
        story.append(Spacer(1, 0.5 * cm))

        # Enlace institucional (clicable)
        story.append(Paragraph(
            f'<link href="https://apcebcn.cat/es/" color="{CSS_COLORS["primary"]}">www.apcebcn.cat</link>',
            ParagraphStyle(
                "CoverLink",
                parent=styles["BodyText"],
                alignment=1,
                fontSize=12,
                textColor=_hex_to_rl(CSS_COLORS["primary"])
            )
        ))
        # ⬇⬇⬇ AÑADIR ESTAS DOS LÍNEAS ANTES DEL SALTO ⬇⬇⬇

        story.append(NextPageTemplate('Normal'))
        story.append(PageBreak())







    # === estilos extra para la página final ===
    styles.add(ParagraphStyle(name="CenterBig", parent=styles["BodyText"],
                            alignment=1, fontSize=14,
                            textColor=_hex_to_rl(CSS_COLORS["brand_dark"])))
    styles.add(ParagraphStyle(name="Center", parent=styles["BodyText"],
                            alignment=1, fontSize=11,
                            textColor=_hex_to_rl(CSS_COLORS["text"])))
    styles.add(ParagraphStyle(name="SmallCorner", parent=styles["BodyText"],
                            alignment=2, fontSize=8,
                            textColor=_hex_to_rl("#777777")))

    def append_closing_page(story, styles, logo_path=LOGO_CLOSING):
        # Mida reduïda (mantenint la ràtio 16:9 original de la imatge) perquè, juntament
        # amb la llegenda del període, càpiga còmodament en l'alçada disponible de la
        # pàgina panoràmica (PDF_PAGE_SIZE), més baixa que l'antic A4 apaïsat.
        closing_block = []
        try:
            logo = RLImage(logo_path, width=22*cm, height=12.375*cm)
            logo.hAlign = 'CENTER'
            closing_block.append(Spacer(1, 0*cm))
            closing_block.append(logo)
        except Exception:
            closing_block.append(Spacer(1, 9.0*cm))
        # Període de referència de l'Estudi d'Oferta (Atlas) mostrat a la darrera pàgina.
        closing_block.append(Spacer(1, 0.3*cm))
        closing_block.append(Paragraph(f"{OFERTA_PUBLICADA[-2:]}_{ATLAS_ANY}", styles["SmallCorner"]))
        story.append(KeepTogether(closing_block))


    # === Portada ===
    append_cover_page(story, styles, location_name=location_name, logo_path=LOGO_APCE)


    story.append(Paragraph(
        f"Informe de mercat residencial (APCE): Municipi de {location_name}",
        styles["TitleBrand"]
    ))
    story.append(Spacer(1, 0.4*cm))
    story.append(Paragraph(f"Darreres dades dels indicadors socioeconòmics i del mercat residencial a {location_name}", styles["Section"]))

    if kpis and len(kpis) > 0:
        # Cada KPI és una petita targeta de dues línies: etiqueta a sobre (petita, en majúscules) i valor destacat a sota (amb la
        # variació de color si n'hi ha). Les targetes van agrupades per temes (GRUPS_KPI): una banda amb el nom del grup i, a sota,
        # la seva graella de 4 columnes. Cada grup va sencer a una pàgina (KeepTogether), de manera que el bloc ocupa les pàgines
        # que calguin (2, 3 i, si cal, 4) sense deixar una banda separada de les seves targetes.
        ncols, _fl, _fv, _hmin, _pad = 4, 8, 13, 1.0, 4
        _ample_col = doc.width / ncols
        for nom_grup, items_grup in agrupa_kpis(kpis):
            paragrafs = []
            for label, val, delta in items_grup:
                label_html = f'<font size="{_fl}" color="{CSS_COLORS["brand_dark"]}"><b>{label.upper()}</b></font>'
                value_html = f'<font size="{_fv}" color="{CSS_COLORS["text"]}"><b>{val}</b></font>'
                delta_html = (" " + _delta_fmt(delta)) if delta else ""
                paragrafs.append(Paragraph(f"{label_html}<br/>{value_html}{delta_html}", styles["KPICard"]))
            nrows = (len(paragrafs) + ncols - 1) // ncols
            n_plenes = len(paragrafs)
            while len(paragrafs) < nrows * ncols:
                paragrafs.append(Paragraph("", styles["KPICard"]))
            kpi_data = [paragrafs[r*ncols:(r+1)*ncols] for r in range(nrows)]
            # L'alçada de cada fila es calcula amb el text ja partit, perquè cap etiqueta llarga quedi tallada.
            _alcades = [max(_hmin * cm, max(p.wrap(_ample_col - 16, 1000)[1] for p in fila) + 2 * _pad) for fila in kpi_data]
            kpi_tbl = Table(kpi_data, colWidths=[_ample_col]*ncols, rowHeights=_alcades)
            kpi_tbl.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), _hex_to_rl(CSS_COLORS["accent"])),
                ('BOX', (0,0), (-1,-1), 0.5, _hex_to_rl(CSS_COLORS["bg"])),
                ('INNERGRID', (0,0), (-1,-1), 2, _hex_to_rl(CSS_COLORS["bg"])),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('LEFTPADDING', (0,0), (-1,-1), 8),
                ('RIGHTPADDING', (0,0), (-1,-1), 8),
                ('TOPPADDING', (0,0), (-1,-1), _pad),
                ('BOTTOMPADDING', (0,0), (-1,-1), _pad),
            ] + [('BACKGROUND', (j % ncols, j // ncols), (j % ncols, j // ncols), _hex_to_rl(CSS_COLORS["bg"]))
                 for j in range(n_plenes, nrows * ncols)]))
            banda = Paragraph(nom_grup, styles["KPIBand"])
            story.append(KeepTogether([banda, kpi_tbl]))

    else:
        story.append(Paragraph("No hi ha KPIs disponibles.", styles["Small"]))

    story.append(Spacer(1, 0.1*cm))
    story.append(PageBreak())
    # ====== SECCIONES con salto de página entre ellas ======
    for si, (section_title, items) in enumerate(sections):
        # Banda de color amb el nom del bloc temàtic (Producció, Compravendes, Preus...):
        # dona una jerarquia visual clara entre blocs, similar a un separador de capítol.
        band = Paragraph(section_title, styles["SectionBand"])
        band.keepWithNext = True
        story.append(band)
        story.append(Spacer(1, TITLE_SPACING_CM*cm))

        for kind, payload in items:
            if kind == "table":
                title, df = payload
                hdr = Paragraph(title, styles["Section"])
                hdr.keepWithNext = True
                story.append(hdr)
                try:
                    df_disp = df.data if hasattr(df, "data") else df
                    tbl = _styled_table_from_df(df_disp, max_rows=None)
                    story.append(tbl)
                except Exception:
                    story.append(Paragraph("[No s'ha pogut mostrar la taula]", styles["Small"]))
                story.append(Spacer(1, 1*cm))

            elif kind == "fig":
                title, png_bytes = payload
                hdr = Paragraph(title, styles["Section"])
                hdr.keepWithNext = True
                img = Image(io.BytesIO(png_bytes), width=23*cm, height=11*cm)
                story.append(KeepTogether([hdr, img]))
                story.append(Spacer(1, 1*cm))

            elif kind == "pagebreak":
                story.append(PageBreak())

            elif kind == "text":
                story.append(Paragraph(payload, styles["Small"]))
                story.append(Spacer(1, 0.3*cm))

        if si < len(sections) - 1:
            story.append(Spacer(1, 0.5*cm))
            story.append(CondPageBreak(8*cm))  # rompe si quedan < 8 cm libres
    story.append(NextPageTemplate('Minimal'))
    append_closing_page(story, styles, logo_path=LOGO_CLOSING)
    doc.build(story)
    buffer.seek(0)
    return buffer.read()


# ========== HELPERS EXTRA (ALTRES INDICADORS) ==========
def mpl_donut(labels, values) -> bytes:
    fig, ax = _mpl_base()
    donut_colors = rampa_ordinal(len(labels))
    wedges, texts, autotexts = ax.pie(
        values, labels=labels, startangle=90, colors=donut_colors,
        wedgeprops=dict(width=0.45, edgecolor=CSS_COLORS["bg"]),
        autopct="%1.1f%%", pctdistance=0.75
    )
    for t in texts:
        t.set_fontsize(9)
        t.set_color(CSS_COLORS["text"])
    for at, color in zip(autotexts, donut_colors):
        # sobre els dos tons clars de la rampa, el percentatge en fosc
        at.set_color(CSS_COLORS["text"] if color in RAMPA_TERRACOTA[:2] else "white")
        at.set_fontsize(9)
        at.set_weight("bold")
    ax.axis("equal")
    ax.grid(False)
    return _mpl_finish(fig)

def _map_df_mun_idescat_basic(df_mun_idescat: pd.DataFrame, selected_mun: str) -> Optional[pd.DataFrame]:
    """
    Devuelve un DataFrame con una columna adicional 'nombre_largo'
    que mapea las variables internas (de df_mun_idescat) a sus nombres
    descriptivos en catalán, eliminando el sufijo del municipio.

    Se usa para extraer valores agregados (last_year, last_value) de
    indicadores demográficos, económicos o laborales.
    """

    if df_mun_idescat is None or "variable" not in df_mun_idescat.columns:
        return None

    # Diccionario maestro de variables reconocidas
    name_map = {
        # ECONOMIA I RENDA
        "IRPF_Base_imposable": "Base imposable mitjana de l’IRPF (€)",
        "Pensionistes_Total": "Nombre de pensionistes",
        "Parc_vehicles_Total": "Parc total de vehicles",
        "Residus_mun_per_capita": "Residus municipals per càpita (kg/hab/dia)",

        # MERCAT LABORAL
        "AfiliatSS_Agricultura": "Afiliats a la Seguretat Social – Agricultura",
        "AfiliatSS_Construcció": "Afiliats a la Seguretat Social – Construcció",
        "AfiliatSS_Indústria": "Afiliats a la Seguretat Social – Indústria",
        "AfiliatSS_Serveis": "Afiliats a la Seguretat Social – Serveis",
        "AfiliatSS_Total": "Afiliats a la Seguretat Social – Total",
        "Atur registrat_Total": "Atur registrat – Total",
        "poblacio_activa": "Població activa",
        "poblacio_ocupada": "Població ocupada",
        "poblacio_desocupada": "Població desocupada",
        "poblacio_inactiva": "Població inactiva",

        # DEMOGRAFIA
        "Matrimonis_Total": "Nombre de matrimonis",
        "Naixements_Total": "Nombre de naixements",
    }

    df = df_mun_idescat.copy()
    df["variable_sin_municipi"] = df["variable"].astype(str).str.replace(
        f"_{selected_mun}$", "", regex=True
    )
    df["nombre_largo"] = df["variable_sin_municipi"].map(name_map)
    return df


def _pick_last_val(df_long: pd.DataFrame, long_label: str):
    try:
        row = df_long.loc[df_long["nombre_largo"] == long_label].iloc[0]
        return int(row["last_year"]), float(row["last_value"])
    except Exception:
        return None, None


# Quants decimals té cada indicador d'"Altres indicadors". La resta són recomptes i
# van arrodonits a l'enter, igual que al PDF.
DECIMALS_ALTRES_INDICADORS = {
    "Residus municipals per càpita (kg/hab/dia)": 2,
}


def _st_metric_pick(sel_df: pd.DataFrame, nombre_largo: str):
    """st_metric per a un indicador de sel/df_mun_idescat (etiqueta + any entre
    parèntesis). Mostra 'No disponible' si el municipi no té dada per a aquest
    indicador (p. ex. un indicador d'EMEX sense valor per a aquell municipi)."""
    year, val = _pick_last_val(sel_df, nombre_largo)
    if year is None or val is None:
        st_metric(label=nombre_largo, value="No disponible")
    else:
        # int() TRUNCAVA: els residus per habitant i dia (1,71 kg) sortien com a "1"
        # als 946 municipis, i l'atur registrat, que són mitjanes anuals, perdia
        # sempre la part decimal cap avall (450,7 -> 450). El PDF ja ho feia bé; ara
        # la web fa exactament el mateix, així que els dos diuen el mateix número.
        dec = DECIMALS_ALTRES_INDICADORS.get(nombre_largo, 0)
        st_metric(label=f"{nombre_largo} ({year})", value=f"{float(val):,.{dec}f}")

# ========== GENERADOR — MUNICIPI (ORDEN COHERENTE) ==========
def _log_pdf():
    """Deixa constància al log del SERVIDOR de per què un bloc del PDF no ha sortit.

    Els blocs de la fitxa van dins d'un try/except a propòsit: si el municipi no
    surt a l'estudi d'oferta, la diapositiva simplement no hi és i el lector no
    ha de llegir cap excusa. El que no es podia distingir era això -- "no hi ha
    dada, ometo" -- d'un error de programació que esborrava en silenci una secció
    que sí que hi hauria de ser. Una línia per bloc omès, només al log; el PDF
    surt exactament igual."""
    try:
        exc = sys.exc_info()[1]
        tb = traceback.extract_tb(sys.exc_info()[2])
        lloc = f"línia {tb[-1].lineno}" if len(tb) else "?"
        print(f"[PDF] bloc omès ({lloc}): {type(exc).__name__}: {exc}", file=sys.stderr)
    except Exception:
        pass


# ---- Indicadors addicionals de l'informe del municipi ---------------------------------------------------------------
# Fitxer amb els indicadors vigents (nov. 2026) de 212 municipis (els de més de 5.000 habitants). S'enllaça pel codi INE
# i només es fa servir per ampliar la llista de targetes de les pàgines 2 i 3 del PDF: si un municipi no hi és, l'informe
# queda exactament com abans.
INDICADORS_MUNICIPI_FILE = "Resources/JSON/indicadors_municipi_2026-11.json"


@st.cache_data(show_spinner=False)
def carrega_indicadors_municipi():
    """Taula d'indicadors addicionals indexada pel codi INE (enter); buida si el fitxer no hi és."""
    try:
        with open(INDICADORS_MUNICIPI_FILE, encoding="utf-8") as f:
            taula = pd.DataFrame(json.load(f))
        taula["codi_ine"] = pd.to_numeric(taula["codi_ine"], errors="coerce")   # al fitxer és text, amb o sense zero inicial
        taula = taula.dropna(subset=["codi_ine"]).astype({"codi_ine": int}).set_index("codi_ine")
    except Exception:
        return pd.DataFrame()
    return _amb_oferta_atlas(taula)


def _amb_oferta_atlas(taula):
    """Substitueix els indicadors d'oferta del fitxer pels calculats amb DATA_FILE_ATLAS_OFERTA (ATLAS_PERIODES). L'esforç
    de compra manté la relació quota/preu i la renda del fitxer; només canvia el preu de l'obra nova en oferta."""
    atlas = pd.read_json(DATA_FILE_ATLAS_OFERTA)
    atlas["codi_ine"] = pd.to_numeric(atlas["municipality_id"], errors="coerce")
    anterior, actual = (atlas[atlas["period_id"] == p].groupby("codi_ine") for p in ATLAS_PERIODES[-2:])
    unitats = actual.size().reindex(taula.index)
    preu_milers = pd.to_numeric(actual["price"].mean(), errors="coerce").reindex(taula.index) / 1000
    quota_per_preu = (taula["quota_hipoteca_transaccio_mensual"] / taula["preu_transaccio_milers"]).replace([np.inf, -np.inf], np.nan).mean()
    taula["habitatges_en_oferta_abs"] = unitats
    taula["habitatges_en_oferta_pob_1000"] = unitats / taula["poblacio"] * 1000
    taula["habitatges_en_oferta_variacio_pct"] = (unitats / anterior.size().reindex(taula.index) - 1) * 100
    taula["esforc_oferta_pct"] = preu_milers * quota_per_preu * 12 / taula["renda_neta_llar"] * 100
    return taula


def _num_ca(v, decimals=1, sufix="", signe=False):
    """Número amb format català (milers amb punt, decimals amb coma)."""
    txt = f"{float(v):{'+' if signe else ''},.{decimals}f}"
    return txt.replace(",", "\x00").replace(".", ",").replace("\x00", ".") + sufix


# (columna del fitxer, etiqueta de la targeta, decimals, sufix, amb signe?)
_INDICADORS_ADDICIONALS = [
    # Demogràfic i mobilitat
    ("pes_25_35_pct", "Població 25–34 anys (% del total)", 1, "%", False),
    ("pes_35_44_pct", "Població 35–44 anys (% del total)", 1, "%", False),
    ("naixements_pob_pct", "Naixements (% de la població)", 1, "%", False),
    ("nupcialitat_pob_pct", "Nupcialitat (% de la població)", 1, "%", False),
    ("immigracio_interior_pob_pct", "Immigració interior (% població)", 1, "%", False),
    ("immigracio_exterior_pob_pct", "Immigració exterior (% població)", 1, "%", False),
    ("emigracio_interior_pob_pct", "Emigració interior (% població)", 1, "%", False),
    ("emigracio_exterior_pob_pct", "Emigració exterior (% població)", 1, "%", False),
    # Socioeconòmic i esforç
    ("atur_pob_pct", "Atur registrat (% de la població)", 1, "%", False),
    ("renda_neta_persona", "Renda neta per persona", 0, " €", False),
    ("esforc_transaccio_pct", "Esforç de compra (preu de transacció)", 1, "%", False),
    ("esforc_oferta_pct", "Esforç de compra (obra nova en oferta)", 1, "%", False),
    ("esforc_lloguer_pct", "Esforç de lloguer", 1, "%", False),
    ("diferencial_esforc_transaccio_lloguer", "Esforç de compra – esforç de lloguer", 1, " p.p.", True),
    # Activitat del mercat i cens
    ("transaccions_obra_nova_pob_1000", "Compravendes nou per 1.000 hab. (2025)", 2, "", False),
    ("transaccions_segona_ma_pob_1000", "Compravendes segona mà per 1.000 hab. (2025)", 2, "", False),
    ("contractes_lloguer_pob_pct", "Contractes de lloguer (% de la població) (2025)", 1, "%", False),
    ("habitatges_finalitzats", "Habitatges acabats (últims 10 anys)", 0, "", False),
    ("estoc_estimat_obra_nova", "Saldo d'obra nova (% de la població)", 1, "%", True),
    ("pes_estoc_habitatge_construit_pct", "Saldo d'obra nova (% dels acabats)", 1, "%", True),
    ("habitatges_en_oferta_abs", "Habitatges nous en oferta", 0, "", False),
    ("habitatges_en_oferta_pob_1000", "Habitatges nous en oferta per 1.000 hab.", 2, "", False),
    ("habitatges_en_oferta_variacio_pct", "Habitatges nous en oferta (var. anual)", 1, "%", True),
    ("pct_educacio_superior_c21", "Població amb educació superior (2021)", 1, "%", False),
]


def kpis_addicionals_municipi(selected_mun, kpis_existents=()):
    """Targetes (etiqueta, valor, variació) dels indicadors addicionals d'un municipi, en el mateix ordre que el fitxer.
    No repeteix cap etiqueta que ja hi sigui i omet els indicadors sense dada. Llista buida si el municipi no hi és."""
    taula = carrega_indicadors_municipi()
    if taula.empty:
        return []
    fila_codi = maestro_mun.loc[maestro_mun["Municipi"] == selected_mun, "Codi"]
    if fila_codi.empty or int(fila_codi.iloc[0]) not in taula.index:
        return []
    fila = taula.loc[int(fila_codi.iloc[0])]
    ja_hi_son = {k[0] for k in kpis_existents}
    targetes = []
    for columna, etiqueta, decimals, sufix, signe in _INDICADORS_ADDICIONALS:
        valor = fila.get(columna)
        if etiqueta in ja_hi_son or valor is None or pd.isna(valor):
            continue
        targetes.append((etiqueta, _num_ca(valor, decimals, sufix, signe), None))
    return targetes


def generar_pdf_municipi_tot(
    selected_mun: str,
    # --- Producció
    table_mun_prod: pd.DataFrame, table_mun_prod_y: pd.DataFrame,
    table_mun_prod_pluri: pd.DataFrame, table_mun_prod_uni: pd.DataFrame,
    selected_columns_ini: List[str], selected_columns_fin: List[str],
    # --- Compravendes
    table_mun_tr: pd.DataFrame, table_mun_tr_y: pd.DataFrame,
    # --- Preus
    table_mun_pr: pd.DataFrame, table_mun_pr_y: pd.DataFrame,
    # --- Superfície
    table_mun_sup: pd.DataFrame, table_mun_sup_y: pd.DataFrame,
    # --- Lloguer
    table_mun_llog: pd.DataFrame, table_mun_llog_y: pd.DataFrame,
    # --- Altres indicadors (dataframes globales ya cargados)
    censo_2021=None, DT_mun_y=None, idescat_muns=None, rentaneta_mun=None, tabla_estudi_oferta=None,
    # --- Comparativa amb la província (opcional: None si no s'ha pogut determinar la província)
    selected_prov: Optional[str] = None,
    table_prov_prod_y: Optional[pd.DataFrame] = None,
    table_prov_tr_y: Optional[pd.DataFrame] = None,
    table_prov_pr_y: Optional[pd.DataFrame] = None,
    table_prov_llog_y: Optional[pd.DataFrame] = None,
    table_prov_q: Optional[tuple] = None,   # (producció, compravendes, preus, lloguer) TRIMESTRALS de la província
    # --- Comparativa amb la capital de província (opcional: None si el municipi ÉS la capital)
    selected_capital: Optional[str] = None,
    table_cap_prod_y: Optional[pd.DataFrame] = None,
    table_cap_tr_y: Optional[pd.DataFrame] = None,
    table_cap_pr_y: Optional[pd.DataFrame] = None,
    table_cap_llog_y: Optional[pd.DataFrame] = None,
    table_cap_q: Optional[tuple] = None,
    # --- Comparativa amb la comarca (opcional: None si no s'ha pogut determinar la comarca)
    selected_comarca: Optional[str] = None,
    table_comarca_prod_y: Optional[pd.DataFrame] = None,
    table_comarca_tr_y: Optional[pd.DataFrame] = None,
    table_comarca_pr_y: Optional[pd.DataFrame] = None,
    table_comarca_llog_y: Optional[pd.DataFrame] = None,
    table_comarca_q: Optional[tuple] = None,
    # --- Comparativa amb els 10 municipis més propers (el crider només prepara les
    # dades cru, la taula final es construeix aquí dins amb _build_comp_df_wide)
    municipis_propers: Optional[List[str]] = None,
    tables_municipis_propers: Optional[dict] = None,
    # --- Comparativa de l'Estudi d'Oferta (Atlas) amb els municipis més propers: llista
    # de 3 taules ja construïdes (Total, Unifamiliars, Plurifamiliars) pel crider
    tabla_estudi_oferta_propers: Optional[list] = None,
):
    """Genera el PDF del municipi con secciones ordenadas (tabla(s) → gráfico(s)) y salto de página entre indicadores."""
    # ==========================
    # 1) KPIs
    # ==========================
    kpis_pdf = []

    def _kpi_cens(valor, sufix="", decimals=1):
        # El cens de l'INE només existeix del 2021. Un municipi sense dada surt com a
        # "No disponible", igual que a les targetes de la web, no "nan%".
        return f"{float(valor):.{decimals}f}".replace(".", ",") + sufix if pd.notna(valor) else "No disponible"

    def _any_en_curs_publicat(col_raw):
        """L'any en curs, si la FONT ja n'ha publicat prou trimestres (None si no).

        Es decideix per família d'indicador -- tots els municipis alhora -- i no
        pels valors del municipi: un 0 és una dada als recomptes (36 iniciats al
        1r trimestre i cap al 2n són dos trimestres publicats), i si el criteri
        fos "el municipi té dos trimestres diferents de 0", un poble sense
        habitatges plurifamiliars al 2n trimestre quedava a l'any anterior mentre
        la resta de la fitxa ja anava al 2026. Mateix criteri que el desplegable
        d'any de la web (year_selector_options)."""
        for any_ in range(CURRENT_YEAR_LIMIT, LAST_CLOSED_YEAR, -1):
            if _any_amb_prou_periodes(col_raw, any_, df_quarterly=DT_mun):
                return str(any_)
        return None

    def _last_real_year(table_y, table_q, col, col_raw=None):
        """Any de referència de `col`. Si es dóna `col_raw` (columna cruda de DT_mun,
        p. ex. "iniviv_pluri_Abrera"), l'any en curs hi surt tan bon punt la font
        n'ha publicat prou trimestres (_any_en_curs_publicat) i, si no, l'últim any
        tancat. Sense `col_raw`, l'últim any amb dada real del municipi, consultant
        primer la taula trimestral (table_q) i després l'anual (table_y). Anàleg a
        last_available_year(), però per a les taules ja tidificades per
        municipi que _safe_add_kpi ja rep (índex 'Trimestre'/'Any', nom de
        columna amigable en lloc del cru amb prefix de last_available_year)."""
        if col_raw is not None:
            any_curs = _any_en_curs_publicat(col_raw)
            if any_curs is not None:
                return any_curs
            if table_y is not None and col in table_y.columns:
                valid_y = table_y[col].dropna()
                if not valid_y.empty:
                    return str(valid_y.index[-1])
            return None
        any_anual = None
        if table_y is not None and col in table_y.columns:
            valid_y = table_y[col].dropna()
            if not valid_y.empty:
                any_anual = str(valid_y.index[-1])
        if table_q is not None and col in table_q.columns:
            valid = table_q[col].dropna()
            if not valid.empty:
                any_trim = str(valid.index[-1])[:4]
                # Un any que encara no és a la taula anual és un any en curs. La
                # targeta només l'ensenya si ja té dos trimestres publicats: amb un
                # de sol, la fitxa deia "Compravendes (2026): 35" per un trimestre
                # d'Abrera al costat dels 178 de l'any 2025 sencer, i es llegia com
                # un desplome. Amb el segon trimestre hi torna sola, ja com a
                # acumulat del semestre. Les taules no hi tenen res a veure: la
                # trimestral s'actualitza amb un sol trimestre i l'anual només
                # incorpora l'any quan la font l'ha publicat sencer.
                es_any_en_curs = any_anual is None or any_trim > any_anual
                if not es_any_en_curs or len(_subperiodes_any(table_q, col, any_trim)) >= 2:
                    return any_trim
        return any_anual

    def _safe_add_kpi(table_y, table_q, col, label, prefix=None):
        # Abans es forçava year=CURRENT_YEAR_LIMIT: si aquest municipi/indicador
        # encara no tenia dada del darrer any, indicator_year() no llançava cap
        # excepció, simplement retornava NaN -- el "except" mai s'activava i el
        # KPI es mostrava literalment com "nan". Ara es detecta primer quin és
        # l'any de referència de l'indicador (vegeu _last_real_year); si el
        # municipi no hi té valor, la targeta diu "No disponible" en lloc de
        # tornar a l'any anterior, perquè tota la fitxa vagi al mateix any.
        year = _last_real_year(table_y, table_q, col, col_raw=(f"{prefix}{selected_mun}" if prefix else None))
        if year is None:
            kpis_pdf.append((label, "No disponible", None))
            return
        try:
            val = indicator_year(table_y, table_q, year, col, "level")
            var = indicator_year(table_y, table_q, year, col, "var", decimals=1)
            if pd.isna(val):
                raise ValueError("sense valor")
        except Exception:
            kpis_pdf.append((label, "No disponible", None))
            return
        # isfinite i no només notna: quan l'any anterior va ser 0 la variació és
        # infinita (107 municipis passen de 0 habitatges iniciats el 2024 a algun
        # el 2025) i pd.notna(inf) és True, o sigui que el PDF hauria escrit
        # "inf%". A la web ho para st_metric(); aquí els KPI es construeixen a
        # part i no hi passen.
        var_str = f"{var}%" if pd.notna(var) and np.isfinite(var) else None
        kpis_pdf.append((f"{label} ({year})", f"{val:,.0f}".replace(",", "."), var_str))

    # Producció — totals + tipologies
    _safe_add_kpi(table_mun_prod_y, table_mun_prod, "Habitatges iniciats", "Habitatges iniciats", "iniviv_")
    _safe_add_kpi(table_mun_prod_y, table_mun_prod, "Habitatges acabats", "Habitatges acabats", "finviv_")
    _safe_add_kpi(table_mun_prod_y, table_mun_prod, "Habitatges iniciats plurifamiliars", "Iniciats plurifamiliars", "iniviv_pluri_")
    _safe_add_kpi(table_mun_prod_y, table_mun_prod, "Habitatges iniciats unifamiliars", "Iniciats unifamiliars", "iniviv_uni_")
    _safe_add_kpi(table_mun_prod_y, table_mun_prod, "Habitatges acabats plurifamiliars", "Acabats plurifamiliars", "finviv_pluri_")
    _safe_add_kpi(table_mun_prod_y, table_mun_prod, "Habitatges acabats unifamiliars", "Acabats unifamiliars", "finviv_uni_")
    try:
        if DT_mun_y is not None:
            col_prov = f"calprovgene_{selected_mun}"
            col_def  = f"caldefgene_{selected_mun}"
            cols_ok = [c for c in [col_prov, col_def] if c in DT_mun_y.columns]
            if cols_ok:
                # Base limpia (desde 2000)
                df_vpo = (
                    DT_mun_y.loc[:, ["Fecha"] + cols_ok]
                    .dropna(how="all", subset=cols_ok)
                    .assign(Fecha=lambda d: pd.to_numeric(d["Fecha"], errors="coerce").astype("Int64"))
                    .dropna(subset=["Fecha"])
                    .assign(Fecha=lambda d: d["Fecha"].astype(int))
                    .sort_values("Fecha")
                    .drop_duplicates(subset=["Fecha"], keep="last")
                )
                df_vpo = df_vpo[df_vpo["Fecha"] >= 2000]

                for col, label in [
                    (col_prov, "Qualificacions provisionals d'HPO"),
                    (col_def,  "Qualificacions definitives d'HPO"),
                ]:
                    if col in df_vpo.columns and not df_vpo[col].dropna().empty:
                        df_col = df_vpo.dropna(subset=[col])
                        last_year = int(df_col["Fecha"].iloc[-1])
                        last_val  = float(df_col[col].iloc[-1])
                        # delta vs. año anterior (si existe y no es 0)
                        prev = df_col.loc[df_col["Fecha"] == last_year - 1, col]
                        delta = None
                        if not prev.empty and float(prev.iloc[0]) != 0:
                            delta = f"{(100.0 * (last_val / float(prev.iloc[0]) - 1)):.1f}%"

                        kpis_pdf.append((
                            f"{label} ({last_year})",
                            f"{last_val:,.0f}".replace(",", "."),
                            delta
                        ))
    except Exception:
        _log_pdf()

    # Compravendes
    _safe_add_kpi(table_mun_tr_y, table_mun_tr, "Compravendes d'habitatge total", "Compravendes", "trvivt_")
    _safe_add_kpi(table_mun_tr_y, table_mun_tr, "Compravendes d'habitatge de segona mà", "Compravendes segona mà", "trvivs_")
    _safe_add_kpi(table_mun_tr_y, table_mun_tr, "Compravendes d'habitatge nou", "Compravendes habitatge nou", "trvivn_")

    # Preus
    _safe_add_kpi(table_mun_pr_y, table_mun_pr, "Preu d'habitatge total", "Preu €/m²", "prvivt_")
    _safe_add_kpi(table_mun_pr_y, table_mun_pr, "Preu d'habitatge de segona mà", "Preu €/m² segona mà", "prvivs_")
    _safe_add_kpi(table_mun_pr_y, table_mun_pr, "Preu d'habitatge nou", "Preu €/m² nou", "prvivn_")

    # Superfície
    _safe_add_kpi(table_mun_sup_y, table_mun_sup, "Superfície mitjana total", "Superfície mitjana (m² construït)", "supert_")
    _safe_add_kpi(table_mun_sup_y, table_mun_sup, "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana segona mà (m² construït)", "supers_")
    _safe_add_kpi(table_mun_sup_y, table_mun_sup, "Superfície mitjana d'habitatge nou", "Superfície mitjana nou (m² construït)", "supern_")

    # Lloguer
    _safe_add_kpi(table_mun_llog_y, table_mun_llog, "Nombre de contractes de lloguer", "Contractes de lloguer", "trvivalq_")
    _safe_add_kpi(table_mun_llog_y, table_mun_llog, "Rendes mitjanes de lloguer", "Renda mitjana lloguer (€/mes)", "pmvivalq_")
    # === Altres indicadors -> IRPF al bloque de KPIs ===
    # === BLOQUE UNIFICADO: Altres indicadors (df_mun_idescat) ===
    try:
        if censo_2021 is not None:
            row = censo_2021[censo_2021["Municipi"] == selected_mun].iloc[0]

            # evita duplicados si este bloque se ejecuta más de una vez
            parc_labels = {
                "Propietat", "Habitatges principals", "Habitatges no principals",
                "Habitatges en lloguer", "Edat mitjana habitatges", "Superfície mitjana (m²)",
                "Habitatges en propietat (2021)", "Habitatges principals (2021)",
                "Habitatges no principals (2021)", "Habitatges en lloguer (2021)",
                "Edat mitjana habitatges (2021)", "Superfície mitjana (m²) (2021)",
            }
            kpis_pdf = [k for k in kpis_pdf if k[0] not in parc_labels]

            parc_kpis = [
                ("Habitatges en propietat (2021)",    _kpi_cens(row['Perc_propiedad'], "%"), None),
                ("Habitatges principals (2021)",      _kpi_cens(100.0 - row['Perc_noprincipales_y'], "%"), None),
                ("Habitatges no principals (2021)",   _kpi_cens(row['Perc_noprincipales_y'], "%"), None),
                ("Habitatges en lloguer (2021)",      _kpi_cens(row['Perc_alquiler'], "%"), None),
                ("Edat mitjana habitatges (2021)",    _kpi_cens(row['Edad media']), None),
                ("Superfície mitjana (m²) (2021)",    _kpi_cens(row['Superficie media']), None),
            ]

            # Añadirlos al final del listado de KPIs
            kpis_pdf.extend(parc_kpis)
    except Exception:
        _log_pdf()
    try:
        df_long = _map_df_mun_idescat_basic(df_mun_idescat, selected_mun)
        if df_long is not None and not df_long.empty:

            def _append_if_ok(nombre_largo: str, label_fmt: Optional[str] = None, fmt: str = "int"):
                yr, val = _pick_last_val(df_long, nombre_largo)
                if yr is not None and pd.notnull(val):
                    label = label_fmt.format(yr) if label_fmt else f"{nombre_largo} ({yr})"
                    if fmt == "int":
                        val_str = f"{int(round(val)):,}".replace(",", ".")
                    elif fmt == "float1":
                        val_str = f"{float(val):.1f}".replace(".", ",")
                    elif fmt == "float2":
                        val_str = f"{float(val):.2f}".replace(".", ",")
                    else:
                        val_str = str(val)
                    kpis_pdf.append((label, val_str, None))

            # --- MERCAT LABORAL ---
            _append_if_ok("Afiliats a la Seguretat Social – Agricultura")
            _append_if_ok("Afiliats a la Seguretat Social – Construcció")
            _append_if_ok("Afiliats a la Seguretat Social – Indústria")
            _append_if_ok("Afiliats a la Seguretat Social – Serveis")
            _append_if_ok("Afiliats a la Seguretat Social – Total")

            _append_if_ok("Atur registrat – Total")

            _append_if_ok("Població activa")
            _append_if_ok("Població ocupada")
            _append_if_ok("Població desocupada")
            _append_if_ok("Població inactiva")
            # --- ECONOMIA I RENDA ---
            _append_if_ok("Base imposable mitjana de l’IRPF (€)")
            _append_if_ok("Nombre de pensionistes")
            _append_if_ok("Parc total de vehicles")
            _append_if_ok("Residus municipals per càpita (kg/hab/dia)", fmt="float2")

            # --- DEMOGRAFIA ---
            _append_if_ok("Nombre de matrimonis")
            _append_if_ok("Nombre de naixements")

    except Exception as e:
        print(f"⚠️ Error al afegir Altres indicadors al bloc de KPIs: {e}")
        pass



    # ==========================
    # 2) SECCIONES (tabla(s) → gráfico(s))
    # ==========================
    sections: List[Tuple[str, List[Tuple[str, Tuple[str, object]]]]] = []

    # --------- COMPARATIVA AMB LA PROVÍNCIA I LA CAPITAL ---------
    # Contextualitza el municipi enfront de la seva província i de la capital de
    # província, sempre amb xifres absolutes (no percentatges): volums (producció,
    # compravendes) amb la quota que en representa el municipi, i nivells (preus,
    # lloguer) amb la diferència en €.
    items_comp_prov = []
    try:
        def _last_val(df_y, col):
            if df_y is None or col not in df_y.columns:
                return None
            s = pd.to_numeric(df_y[col], errors="coerce").dropna()
            if s.empty:
                return None
            return float(s.iloc[-1])

        def _fmt_num(v):
            return f"{v:,.0f}".replace(",", ".") if v is not None else "n/d"

        def _fmt_eur(v):
            return f"{v:,.0f} €".replace(",", ".") if v is not None else "n/d"

        def _fmt_eur_diff(v):
            if v is None:
                return "n/d"
            sign = "+" if v >= 0 else "−"
            return f"{sign}{abs(v):,.0f} €".replace(",", ".")

        def _fmt_share_pct(v):
            return f"{v:.1f}%".replace(".", ",") if v is not None else "n/d"

        # Any de cada fila: el mateix que la targeta equivalent del resum (_last_real_year),
        # perquè la comparativa no digui 2025 on el resum diu 2026. Es decideix pel municipi i
        # s'aplica igual a la província, la capital, la comarca i els municipis propers: totes
        # les columnes d'una fila són del mateix any. Un any en curs és l'acumulat dels trimestres
        # publicats (indicator_year), com a les targetes.
        _COMP_FILES = [
            # (etiqueta, taula, columna, format, prefix cru, és un volum?)
            ("Habitatges iniciats", 0, "Habitatges iniciats", _fmt_num, "iniviv_", True),
            ("Habitatges acabats", 0, "Habitatges acabats", _fmt_num, "finviv_", True),
            ("Compravendes", 1, "Compravendes d'habitatge total", _fmt_num, "trvivt_", True),
            ("Preu €/m² (total)", 2, "Preu d'habitatge total", _fmt_eur, "prvivt_", False),
            ("Preu €/m² (segona mà)", 2, "Preu d'habitatge de segona mà", _fmt_eur, "prvivs_", False),
            ("Preu €/m² (nou)", 2, "Preu d'habitatge nou", _fmt_eur, "prvivn_", False),
            ("Renda mitjana de lloguer (€/mes)", 3, "Rendes mitjanes de lloguer", _fmt_eur, "pmvivalq_", False),
        ]
        _taules_y_mun = (table_mun_prod_y, table_mun_tr_y, table_mun_pr_y, table_mun_llog_y)
        _taules_q_mun = (table_mun_prod, table_mun_tr, table_mun_pr, table_mun_llog)
        _anys_comp = {
            etiqueta: _last_real_year(_taules_y_mun[idx], _taules_q_mun[idx], col, col_raw=f"{prefix}{selected_mun}")
            for etiqueta, idx, col, _, prefix, _ in _COMP_FILES
        }

        def _etiqueta_any(etiqueta):
            any_ = _anys_comp.get(etiqueta)
            return f"{etiqueta} ({any_})" if any_ else etiqueta

        _nota_any_curs = (
            " Les xifres de l'any en curs són acumulades dels trimestres publicats fins ara."
            if any(a and int(a) > LAST_CLOSED_YEAR for a in _anys_comp.values()) else ""
        )

        def _val_any(table_y, table_q, col, year):
            """Valor de `col` a `year` (any tancat de la taula anual o any en curs en viu,
            com les targetes del resum). None si no n'hi ha."""
            if table_y is None or table_q is None or year is None or col not in table_y.columns:
                return None
            try:
                v = indicator_year(table_y, table_q, str(year), col, "level")
            except Exception:
                return None
            return float(v) if pd.notna(v) and np.isfinite(v) else None

        def _build_comp_df(other_label, taules_y, taules_q):
            rows = []
            for etiqueta, idx, col, _, _, es_volum in _COMP_FILES:
                any_ = _anys_comp[etiqueta]
                val_mun = _val_any(_taules_y_mun[idx], _taules_q_mun[idx], col, any_)
                val_other = _val_any(taules_y[idx], taules_q[idx] if taules_q else None, col, any_)
                if es_volum:
                    # Pes del municipi sobre el conjunt: una diferència absoluta entre un
                    # municipi i tota la seva província no aporta res (l'escala sempre és
                    # molt més gran), però el % que hi representa sí és llegible — a
                    # diferència del % de variació anual, aquest és estable (quota, no
                    # creixement), s'explica a la nota sota el títol de cada taula.
                    share_pct = (val_mun / val_other) * 100.0 if (val_mun is not None and val_other) else None
                    rows.append((_etiqueta_any(etiqueta), _fmt_num(val_mun), _fmt_num(val_other), _fmt_share_pct(share_pct)))
                else:
                    diff = (val_mun - val_other) if (val_mun is not None and val_other is not None) else None
                    rows.append((_etiqueta_any(etiqueta), _fmt_eur(val_mun), _fmt_eur(val_other), _fmt_eur_diff(diff)))
            return pd.DataFrame(
                rows, columns=["Indicador", selected_mun, other_label, "Comparativa"]
            ).set_index("Indicador")

        def _build_comp_df_wide(municipis_ordered, tables_by_municipi):
            """Taula ampla (1 columna per municipi) amb els mateixos 7 indicadors i
            fonts que _build_comp_df, però sense columna de comparativa (% o
            diferència): només el valor de cada municipi en paral·lel, per comparar-ne
            molts alhora. `tables_by_municipi` mapeja nom de municipi -> tupla
            (prod_y, tr_y, pr_y, llog_y, prod_q, tr_q, pr_q, llog_q), inclòs el propi
            selected_mun."""
            data = {}
            for muni in municipis_ordered:
                tabs = tables_by_municipi.get(muni)
                if tabs is None:
                    continue
                data[muni] = [fmt(_val_any(tabs[idx], tabs[idx + 4], col, _anys_comp[etiqueta]))
                              for etiqueta, idx, col, fmt, _, _ in _COMP_FILES]
            return pd.DataFrame(data, index=[_etiqueta_any(f[0]) for f in _COMP_FILES])

        # Nota: la capital de província comparteix nom amb la província a Catalunya
        # (p. ex. Martorell → "Província de Barcelona" I "Barcelona (capital)" —
        # les dues taules dirien "Barcelona" si no es distingeix bé). Per això
        # cada capçalera de columna i cada títol precisen explícitament si es
        # tracta del conjunt de la província o només de la ciutat capital.
        if selected_prov and table_prov_prod_y is not None:
            df_comp_prov = _build_comp_df(
                f"Província de {selected_prov} (conjunt)",
                (table_prov_prod_y, table_prov_tr_y, table_prov_pr_y, table_prov_llog_y), table_prov_q
            )
            items_comp_prov.append((
                "table",
                (
                    f"Comparativa de {selected_mun} amb la província de {selected_prov}"
                    f'<br/><font size="9" color="#777777">Mitjana/suma del conjunt de tots els municipis '
                    f"de la província de {selected_prov}, incloent-hi la capital. A «Comparativa»: pes del "
                    f"municipi sobre el conjunt provincial (%) a producció/compravendes, o diferència en € "
                    f"a preus/lloguer.{_nota_any_curs}</font>",
                    df_comp_prov
                )
            ))

        if selected_capital and table_cap_prod_y is not None:
            df_comp_cap = _build_comp_df(
                f"{selected_capital} (capital)",
                (table_cap_prod_y, table_cap_tr_y, table_cap_pr_y, table_cap_llog_y), table_cap_q
            )
            items_comp_prov.append((
                "table",
                (
                    f"Comparativa de {selected_mun} amb la capital de província ({selected_capital})"
                    f'<br/><font size="9" color="#777777">Dades específiques del municipi capital '
                    f"({selected_capital}), no del conjunt de la província. A «Comparativa»: pes del "
                    f"municipi respecte a la capital (%) a producció/compravendes, o diferència en € "
                    f"a preus/lloguer.{_nota_any_curs}</font>",
                    df_comp_cap
                )
            ))

        if selected_comarca and table_comarca_prod_y is not None:
            # «de la Selva», «d'Osona», «de l'Anoia»...: no sempre «del».
            _de_comarca = ("d'" if selected_comarca == "Osona" else
                           "de l'" if selected_comarca in ("Alt Camp", "Alt Empordà", "Alt Penedès", "Alt Urgell", "Alta Ribagorça", "Anoia", "Urgell") else
                           "de la " if selected_comarca in ("Cerdanya", "Conca de Barberà", "Garrotxa", "Noguera", "Ribera d'Ebre", "Segarra", "Selva", "Terra Alta", "Val d'Aran") else
                           "de les " if selected_comarca == "Garrigues" else "del ") + selected_comarca
            df_comp_comarca = _build_comp_df(
                f"Comarca {_de_comarca}",
                (table_comarca_prod_y, table_comarca_tr_y, table_comarca_pr_y, table_comarca_llog_y), table_comarca_q
            )
            items_comp_prov.append(("pagebreak", None))
            items_comp_prov.append((
                "table",
                (
                    f"Comparativa de {selected_mun} amb la comarca {_de_comarca}"
                    f'<br/><font size="9" color="#777777">Mitjana/suma del conjunt de tots els municipis '
                    f"de la comarca {_de_comarca}, incloent-hi {selected_mun}. A «Comparativa»: pes del "
                    f"municipi sobre el conjunt comarcal (%) a producció/compravendes, o diferència en € "
                    f"a preus/lloguer.{_nota_any_curs}</font>",
                    df_comp_comarca
                )
            ))

        df_comp_municipis_propers = (
            _build_comp_df_wide(municipis_propers, tables_municipis_propers)
            if (municipis_propers and tables_municipis_propers) else None
        )
        if df_comp_municipis_propers is not None and not df_comp_municipis_propers.empty:
            items_comp_prov.append(("pagebreak", None))
            items_comp_prov.append((
                "table",
                (
                    f"Comparativa de {selected_mun} amb els municipis més propers"
                    f'<br/><font size="9" color="#777777">Els municipis es trien per proximitat '
                    f"geogràfica real (distància entre centroides) entre els que tenen informe, no necessàriament "
                    f"de la mateixa comarca. Tots els municipis es comparen per a l'any que indica "
                    f"cada fila.{_nota_any_curs}</font>",
                    df_comp_municipis_propers
                )
            ))
    except Exception:
        _log_pdf()
    if items_comp_prov:
        sections.append(("Comparativa territorial", items_comp_prov))

    # --------- PRODUCCIÓ ---------
    items_produccio = []
    try:
        items_produccio.append((
            "table",
            (f"Evolució trimestral de la producció d'habitatges al municipi de {selected_mun}",
             table_trim(table_mun_prod, TABLE_TRIM_START_YEAR))
        ))
    except Exception:
        _log_pdf()
    try:
        items_produccio.append((
            "table",
            (f"Evolució anual de la producció d'habitatges al municipi de {selected_mun}",
             table_year(table_mun_prod_y, TABLE_ANNUAL_START_YEAR, rounded=False))
        ))
    except Exception:
        _log_pdf()
    try:
        items_produccio.append((
            "fig",
            (f"Evolució trimestral dels habitatges iniciats i acabats al municipi de {selected_mun}",
             mpl_line(table_mun_prod, ["Habitatges iniciats", "Habitatges acabats"], "", "Habitatges",
                      start_year=SERIES_START_YEAR))
        ))
    except Exception:
        _log_pdf()
    try:
        items_produccio.append((
            "fig",
            (f"Evolució anual dels habitatges iniciats i acabats al municipi de {selected_mun}",
             mpl_bar(table_mun_prod_y, ["Habitatges iniciats", "Habitatges acabats"], "", "Habitatges",
                     start_year=SERIES_START_YEAR, force_all_xticks=True))
        ))
    except Exception:
        _log_pdf()
    # Tipologies
    try:
        typ_ini_cols = selected_columns_ini
        typ_ini_palette = [GLOBAL_PALETTE["unifamiliar"] if "unifam" in c.lower()
                           else GLOBAL_PALETTE["plurifamiliar"] if "plurifam" in c.lower()
                           else GLOBAL_PALETTE["total"] for c in typ_ini_cols]
        items_produccio.append((
            "fig",
            (f"Evolució dels habitatges iniciats per tipologia al municipi de {selected_mun}",
             mpl_area(table_mun_prod[typ_ini_cols], typ_ini_cols, "", "Habitatges iniciats",
                      start_year=SERIES_START_YEAR, palette=typ_ini_palette))
        ))
    except Exception:
        _log_pdf()

    try:
        typ_fin_cols = selected_columns_fin
        typ_fin_palette = [GLOBAL_PALETTE["unifamiliar"] if "unifam" in c.lower()
                           else GLOBAL_PALETTE["plurifamiliar"] if "plurifam" in c.lower()
                           else GLOBAL_PALETTE["total"] for c in typ_fin_cols]
        items_produccio.append((
            "fig",
            (f"Evolució dels habitatges acabats per tipologia al municipi de {selected_mun}",
             mpl_area(table_mun_prod[typ_fin_cols], typ_fin_cols, "", "Habitatges acabats",
                      start_year=SERIES_START_YEAR, palette=typ_fin_palette))
        ))
    except Exception:
        _log_pdf()

    # Per superfície
    try:
        items_produccio.append((
            "fig",
            (f"Habitatges iniciats plurifamiliars per superfície al municipi de {selected_mun}",
             mpl_area(table_mun_prod_pluri, table_mun_prod_pluri.columns.tolist(), "", "Habitatges iniciats",
                      start_year=SERIES_START_YEAR))
        ))
    except Exception:
        _log_pdf()
    try:
        items_produccio.append((
            "fig",
            (f"Habitatges iniciats unifamiliars per superfície al municipi de {selected_mun}",
             mpl_area(table_mun_prod_uni, table_mun_prod_uni.columns.tolist(), "", "Habitatges iniciats",
                      start_year=SERIES_START_YEAR))
        ))
    except Exception:
        _log_pdf()
    if items_produccio:
        sections.append(("Producció", items_produccio))
# --------- HABITATGE PROTEGIT (HPO) ---------
    items_vpo = []
    try:
        if DT_mun_y is not None:
            col_prov = f"calprovgene_{selected_mun}"
            col_def  = f"caldefgene_{selected_mun}"
            cols_ok = [c for c in [col_prov, col_def] if c in DT_mun_y.columns]
            if cols_ok:
                df_vpo = DT_mun_y.loc[:, ["Fecha"] + cols_ok].dropna(how="all", subset=cols_ok).copy()
                df_vpo["Fecha"] = pd.to_numeric(df_vpo["Fecha"], errors="coerce").astype("Int64")
                df_vpo = df_vpo.dropna(subset=["Fecha"]).copy()
                df_vpo["Fecha"] = df_vpo["Fecha"].astype(int)
                df_vpo = df_vpo.sort_values("Fecha").drop_duplicates(subset=["Fecha"], keep="last")
                df_vpo = df_vpo[df_vpo["Fecha"] >= 2000].copy()  # desde 2000
                df_vpo = df_vpo.rename(columns={
                    col_prov: "Qualificacions provisionals HPO",
                    col_def:  "Qualificacions definitives HPO"
                })
                df_vpo = df_vpo.set_index("Fecha")

                # Tabla (transpuesta para encajar con tu estilo)
                items_vpo.append((
                    "table",
                    (f"Evolució de les qualificacions anuals d'habitatge protegit (HPO) al municipi de {selected_mun}",
                    df_vpo[df_vpo.index>2012].T)
                ))

                # Gráfico de líneas (desde 2000)
                items_vpo.append((
                    "fig",
                    (f"Evolució anual de les qualificacions d'habitatge protegit (HPO) al municipi de {selected_mun}",
                    mpl_line(
                        df_vpo,
                        [c for c in ["Qualificacions provisionals HPO", "Qualificacions definitives HPO"] if c in df_vpo.columns],
                        title="",
                        ylab="Habitatges",
                        xlab="Any",
                        start_year=2000,
                        force_all_xticks=True
                    ))
                ))
    except Exception:
        _log_pdf()

    if items_vpo:
        sections.append(("Habitatge protegit (HPO)", items_vpo))

    # --------- COMPRAVENDES ---------
    items_comp = []
    try:
        items_comp.append((
            "table",
            (f"Evolució trimestral de les compravendes al municipi de {selected_mun}",
             table_trim(table_mun_tr, TABLE_TRIM_START_YEAR))
        ))
    except Exception:
        _log_pdf()
    try:
        items_comp.append((
            "table",
            (f"Evolució anual de les compravendes al municipi de {selected_mun}",
             table_year(table_mun_tr_y, TABLE_ANNUAL_START_YEAR, rounded=False))
        ))
    except Exception:
        _log_pdf()
    comp_cols = [
        "Compravendes d'habitatge total",
        "Compravendes d'habitatge de segona mà",
        "Compravendes d'habitatge nou"
    ]
    comp_palette = [GLOBAL_PALETTE["total"], GLOBAL_PALETTE["segunda_ma"], GLOBAL_PALETTE["nou"]]
    try:
        items_comp.append((
            "fig",
            (f"Evolució trimestral de les compravendes al municipi de {selected_mun}",
             mpl_line(table_mun_tr, comp_cols, "", "Operacions",
                      start_year=SERIES_START_YEAR, palette=comp_palette))
        ))
    except Exception:
        _log_pdf()
    try:
        items_comp.append((
            "fig",
            (f"Evolució anual de les compravendes al municipi de {selected_mun}",
             mpl_bar(table_mun_tr_y, comp_cols, "", "Operacions",
                     start_year=SERIES_START_YEAR, palette=comp_palette, force_all_xticks=True))
        ))
    except Exception:
        _log_pdf()
    if items_comp:
        sections.append(("Compravendes", items_comp))

    # --------- PREUS ---------
    items_preus = []
    try:
        items_preus.append((
            "table",
            (f"Evolució trimestral dels preus al municipi de {selected_mun}",
             table_trim(table_mun_pr, TABLE_TRIM_START_YEAR))
        ))
    except Exception:
        _log_pdf()
    try:
        items_preus.append((
            "table",
            (f"Evolució anual dels preus €/m² al municipi de {selected_mun}",
             table_year(table_mun_pr_y, TABLE_ANNUAL_START_YEAR, rounded=False))
        ))
    except Exception:
        _log_pdf()
    preus_cols = [
        "Preu d'habitatge total",
        "Preu d'habitatge de segona mà",
        "Preu d'habitatge nou"
    ]
    preus_palette = [GLOBAL_PALETTE["total"], GLOBAL_PALETTE["segunda_ma"], GLOBAL_PALETTE["nou"]]
    try:
        items_preus.append((
            "fig",
            (f"Evolució trimestral dels preus €/m² al municipi de {selected_mun}",
             mpl_line(table_mun_pr, preus_cols, "", "€/m²",
                      start_year=SERIES_START_YEAR, palette=preus_palette))
        ))
    except Exception:
        _log_pdf()
    try:
        items_preus.append((
            "fig",
            (f"Evolució anual dels preus €/m² al municipi de {selected_mun}",
             mpl_bar(table_mun_pr_y, preus_cols, "", "€/m²",
                     start_year=SERIES_START_YEAR, palette=preus_palette, force_all_xticks=True))
        ))
    except Exception:
        _log_pdf()
    if items_preus:
        sections.append(("Preus", items_preus))

    # --------- SUPERFÍCIE ---------
    items_sup = []
    try:
        items_sup.append((
            "table",
            (f"Evolució trimestral de la superfície en m² construïts al municipi de {selected_mun}",
             table_trim(table_mun_sup, TABLE_TRIM_START_YEAR))
        ))
    except Exception:
        _log_pdf()
    try:
        items_sup.append((
            "table",
            (f"Evolució anual de la superfície en m² construïts al municipi de {selected_mun}",
             table_year(table_mun_sup_y, TABLE_ANNUAL_START_YEAR, rounded=False))
        ))
    except Exception:
        _log_pdf()
    sup_cols = [
        "Superfície mitjana total",
        "Superfície mitjana d'habitatge de segona mà",
        "Superfície mitjana d'habitatge nou"
    ]
    sup_palette = [GLOBAL_PALETTE["total"], GLOBAL_PALETTE["segunda_ma"], GLOBAL_PALETTE["nou"]]
    try:
        items_sup.append((
            "fig",
            (f"Evolució trimestral de la superfície en m² construïts al municipi de {selected_mun}",
             mpl_line(table_mun_sup, sup_cols, "", "m²",
                      start_year=SERIES_START_YEAR, palette=sup_palette))
        ))
    except Exception:
        _log_pdf()
    try:
        items_sup.append((
            "fig",
            (f"Evolució anual de la superfície en m² construïts al municipi de {selected_mun}",
             mpl_bar(table_mun_sup_y, sup_cols, "", "m²",
                     start_year=SERIES_START_YEAR, palette=sup_palette, force_all_xticks=True))
        ))
    except Exception:
        _log_pdf()
    if items_sup:
        sections.append(("Superfície", items_sup))

    # --------- LLOGUER ---------
    items_llog = []
    try:
        items_llog.append((
            "table",
            (f"Evolució trimestral del mercat de lloguer al municipi de {selected_mun}",
             table_trim(table_mun_llog, TABLE_TRIM_START_YEAR))
        ))
    except Exception:
        _log_pdf()
    try:
        items_llog.append((
            "table",
            (f"Evolució anual del mercat de lloguer al municipi de {selected_mun}",
             table_year(table_mun_llog_y, TABLE_ANNUAL_START_YEAR, rounded=False))
        ))
    except Exception:
        _log_pdf()
    # Doble eje (trimestral)
    if ("Nombre de contractes de lloguer" in getattr(table_mun_llog, "columns", [])) and \
       ("Rendes mitjanes de lloguer" in getattr(table_mun_llog, "columns", [])):
        try:
            items_llog.append((
                "fig",
                (f"Evolució del mercat de lloguer al municipi de {selected_mun}",
                 mpl_dual_line(table_mun_llog,
                               left_col="Nombre de contractes de lloguer",
                               right_col="Rendes mitjanes de lloguer",
                               left_label="Contractes", right_label="Renda mitjana",
                               left_ylab="Contractes", right_ylab="€ / mes",
                               start_year=SERIES_START_YEAR,
                               force_all_xticks=False))
            ))
        except Exception:
            _log_pdf()
    # Doble eje (anual)
    if ("Nombre de contractes de lloguer" in getattr(table_mun_llog_y, "columns", [])) and \
       ("Rendes mitjanes de lloguer" in getattr(table_mun_llog_y, "columns", [])):
        try:
            items_llog.append((
                "fig",
                (f"Evolució del mercat de lloguer al municipi de {selected_mun}",
                 mpl_dual_bar(table_mun_llog_y,
                              left_col="Nombre de contractes de lloguer",
                              right_col="Rendes mitjanes de lloguer",
                              left_label="Contractes", right_label="Renda mitjana",
                              left_ylab="Contractes", right_ylab="€ / mes",
                              start_year=SERIES_START_YEAR,
                              force_all_xticks=True))
            ))
        except Exception:
            _log_pdf()
    if items_llog:
        sections.append(("Lloguer", items_llog))

    # --------- DEMOGRAFIA: Població ---------
    items_demo_pop = []
    try:
        pop_col = f"poptottine_{selected_mun}"
        if DT_mun_y is not None and pop_col in DT_mun_y.columns:
            df_pop = DT_mun_y.loc[:, ["Fecha", pop_col]].dropna().copy()
            df_pop["Fecha"] = pd.to_numeric(df_pop["Fecha"], errors="coerce").astype("Int64")
            df_pop = df_pop.dropna(subset=["Fecha"]).copy()
            df_pop["Fecha"] = df_pop["Fecha"].astype(int)
            df_pop = df_pop.sort_values("Fecha").drop_duplicates(subset=["Fecha"], keep="last")
            df_pop = df_pop.set_index("Fecha")
            df_pop[pop_col] = pd.to_numeric(df_pop[pop_col], errors="coerce")
            df_pop = df_pop[df_pop.index >= 2000]
            df_pop = df_pop.rename(columns={pop_col: "Població"})

            # KPI población
            try:
                last_year = int(df_pop.index[-1])
                last_val = int(df_pop["Població"].iloc[-1])
                prev_year = last_year - 5
                if prev_year in df_pop.index:
                    prev_val = float(df_pop.loc[prev_year, "Població"])
                    delta = f"{(100.0 * (last_val/prev_val - 1)):.1f}%"
                else:
                    delta = None
                    if len(df_pop) >= 6:
                        prev_val = float(df_pop["Població"].iloc[-6])
                        delta = f"{(100.0 * (last_val/prev_val - 1)):.1f}%"
                kpis_pdf.append(("Població (últim any)", f"{last_val:,.0f}".replace(",", "."), delta))
            except Exception:
                _log_pdf()

            # Tabla (transpuesta)
            items_demo_pop.append((
                "table",
                (f"Evolució anual de la població al municipi de {selected_mun}", df_pop[df_pop.index>=2015].T)
            ))
            # Gráfico línea
            items_demo_pop.append((
                "fig",
                (f"Evolució anual de la població al municipi de {selected_mun}",
                 mpl_line(df_pop, ["Població"], title="", ylab="Persones", xlab="Any",
                          start_year=2000, force_all_xticks=True))
            ))
    except Exception:
        _log_pdf()
    if items_demo_pop:
        sections.append(("Demografia — Població", items_demo_pop))

    # --------- DEMOGRAFIA: Tamaño de llar (Censo 2021) ---------
    items_demo_llar = []
    try:
        if censo_2021 is not None:
            row = censo_2021[censo_2021["Municipi"] == selected_mun].iloc[0]
            labels = ["1", "2", "3", "4", "5 o més"]
            vals = [row.get("1", 0), row.get("2", 0), row.get("3", 0), row.get("4", 0), row.get("5 o més", 0)]
            items_demo_llar.append((
                "fig",
                (f"Distribució per grandària de llar al municipi de {selected_mun} (Cens 2021)",
                 mpl_donut(labels, vals))
            ))
            # KPIs adicionales
            try:
                kpis_pdf.append(("Grandària de la llar més freqüent (2021)", _kpi_cens(row['Tamaño_hogar_frecuente'], decimals=0), None))
                kpis_pdf.append(("Grandària mitjana de la llar (2021)", _kpi_cens(row['Tamaño medio del hogar'], decimals=2), None))
                kpis_pdf.append(("Població nacional (2021)", _kpi_cens(100.0 - row['Perc_extranjera'], "%"), None))
                kpis_pdf.append(("Població estrangera (2021)", _kpi_cens(row['Perc_extranjera'], "%"), None))
            except Exception:
                _log_pdf()
    except Exception:
        _log_pdf()
    if items_demo_llar:
        sections.append(("Demografia — Llar", items_demo_llar))

    # --------- ECONOMIA: Renda neta per llar ---------
    items_renda = []
    try:
        if rentaneta_mun is not None:
            df_rn = rentaneta_mun.rename(columns={"Año": "Any"}).copy()
            col_rn = f"rentanetahogar_{selected_mun}"
            if col_rn in df_rn.columns:
                df_rn = df_rn[["Any", col_rn]].dropna().rename(columns={col_rn: "Renda neta per llar"})
                df_rn = df_rn.set_index("Any")
                try:
                    any_rn = int(df_rn.index[-1])
                    val_rn = float(df_rn.iloc[-1, 0])
                    kpis_pdf.append((f"Renda neta per llar ({any_rn})", f"{val_rn:,.0f}".replace(",", "."), None))
                except Exception:
                    _log_pdf()

                # Tabla (transpuesta)
                items_renda.append((
                    "table",
                    (f"Evolució anual de la renda mitjana neta per llar al municipi de {selected_mun}", df_rn.T)
                ))
                # Gráfico (barras con etiquetas, sin leyenda si 1 serie)
                items_renda.append((
                    "fig",
                    (f"Evolució anual de la renda mitjana neta per llar al municipi de {selected_mun}",
                     mpl_bar(df_rn, ["Renda neta per llar"], title="", ylab="€ per llar",
                             start_year=max(SERIES_START_YEAR, 2015), force_all_xticks=True))
                ))
                
    except Exception:
        _log_pdf()
    if items_renda:
        sections.append(("Economia — Renda", items_renda))

    # --------- OFERTA DE NOVA CONSTRUCCIÓ (APCE) ---------

    items_oferta = []  # <- important: sempre es reinicia

    if (
        tabla_estudi_oferta is not None
        and isinstance(tabla_estudi_oferta, (list, tuple))
        and len(tabla_estudi_oferta) >= 3
    ):
        try:
            tabla_oferta_totals = tabla_estudi_oferta[0].set_index("Variable")
            oferta_tables = [
                (
                    f"Habitatges totals a l'estudi d'oferta de nova construcció APCE {ATLAS_ANY - 1}-{ATLAS_ANY} — {selected_mun}",
                    tabla_oferta_totals
                ),
                (
                    f"Habitatges unifamiliars a l'estudi d'oferta de nova construcció APCE {ATLAS_ANY - 1}-{ATLAS_ANY} — {selected_mun}",
                    tabla_estudi_oferta[1].set_index("Variable")
                ),
                (
                    f"Habitatges plurifamiliars a l'estudi d'oferta de nova construcció APCE {ATLAS_ANY - 1}-{ATLAS_ANY} — {selected_mun}",
                    tabla_estudi_oferta[2].set_index("Variable")
                ),
            ]

            for titulo_tab, df_tab in oferta_tables:
                if df_tab is None or df_tab.empty:
                    continue
                # Quan l'oferta unifamiliar és nul·la, "totals" i "plurifamiliars" surten
                # idèntiques: s'omet la taula de plurifamiliars per no repetir la mateixa
                # informació sense cap explicació.
                if titulo_tab.startswith("Habitatges plurifamiliars") and df_tab.equals(tabla_oferta_totals):
                    continue
                items_oferta.append(("table", (titulo_tab, df_tab)))

            if tabla_estudi_oferta_propers is not None and len(tabla_estudi_oferta_propers) >= 3:
                oferta_propers_tables = [
                    (
                        f"Habitatges totals a l'estudi d'oferta de nova construcció APCE {ATLAS_ANY} — municipis propers a {selected_mun}",
                        tabla_estudi_oferta_propers[0]
                    ),
                    (
                        f"Habitatges unifamiliars a l'estudi d'oferta de nova construcció APCE {ATLAS_ANY} — municipis propers a {selected_mun}",
                        tabla_estudi_oferta_propers[1]
                    ),
                    (
                        f"Habitatges plurifamiliars a l'estudi d'oferta de nova construcció APCE {ATLAS_ANY} — municipis propers a {selected_mun}",
                        tabla_estudi_oferta_propers[2]
                    ),
                ]
                tabla_oferta_totals_propers = tabla_estudi_oferta_propers[0]
                for titulo_tab, df_tab in oferta_propers_tables:
                    if df_tab is None or df_tab.empty:
                        continue
                    if titulo_tab.startswith("Habitatges plurifamiliars") and df_tab.equals(tabla_oferta_totals_propers):
                        continue
                    items_oferta.append(("pagebreak", None))
                    items_oferta.append((
                        "table",
                        (
                            f"{titulo_tab}"
                            f'<br/><font size="9" color="#777777">Els municipis es trien per proximitat geogràfica '
                            f"real entre els que tenen informe, no necessàriament de la mateixa comarca.</font>",
                            df_tab
                        )
                    ))

            if len(items_oferta) > 0:
                sections.append(("Oferta de nova construcció", items_oferta))

        except Exception:
            _log_pdf()

    # (La fitxa de demanda potencial no va al PDF: es mostra només a la web, a Municipis.)
    # Indicadors addicionals (municipis amb dada): s'afegeixen al final de la llista de targetes de les pàgines 2 i 3.
    try:
        kpis_pdf.extend(kpis_addicionals_municipi(selected_mun, kpis_pdf))
    except Exception:
        _log_pdf()

    # ==========================
    # 3) Construir y descargar PDF
    # ==========================
    try:
        pdf_bytes = build_location_pdf_ordered(
            location_name=f"{selected_mun}",
            kpis=kpis_pdf,
            sections=sections
        )
        st.session_state["_informe_pdf_llest"] = {
            "mun": selected_mun, "pdf": pdf_bytes, "nom": f"Informe_{selected_mun}_{datetime.now():%Y%m%d}.pdf"}
        mostra_informe_pdf_llest(selected_mun)
    except Exception as e:
        st.warning(f"No s'ha pogut generar el PDF per a {selected_mun}: {e}")


def mostra_informe_pdf_llest(selected_mun):
    """Targeta «Informe llest» i botó de descàrrega de l'últim informe generat en aquesta sessió.
    L'informe es desa a la sessió (només l'últim) perquè no desaparegui en la primera execució
    següent: canviar el tema, o fins i tot prémer el mateix botó de descàrrega, el feia perdre i
    calia tornar-lo a generar (13 s). Només es mostra si és del municipi triat. Retorna si n'hi havia."""
    llest = st.session_state.get("_informe_pdf_llest")
    if not llest or llest["mun"] != selected_mun:
        return False
    pdf_bytes = llest["pdf"]
    _mida = len(pdf_bytes) / (1024 * 1024)
    _mida_txt = f"{_mida:.1f}".replace(".", ",") + " MB" if _mida >= 1 else f"{len(pdf_bytes) / 1024:.0f} KB"
    st.markdown(
        f'<div class="informe-llest"><span class="informe-llest-icona">✔</span>'
        f'<span><b>Informe llest</b> · {selected_mun}<br><small>PDF · {_mida_txt}</small></span></div>',
        unsafe_allow_html=True,
    )
    st.download_button(
        label="⬇ Descarregar el PDF",
        data=pdf_bytes,
        file_name=llest["nom"],
        mime="application/pdf",
    )
    return True


#Funciones parte de indicadores idescat


def detect_and_coerce_years(df):
    years = sorted({str(c) for c in df.columns if re.fullmatch(r"\d{4}", str(c))}, reverse=True)
    for y in years:
        df[y] = pd.to_numeric(df[y], errors="coerce")
    return years


def add_last_cols(df, years):
    present = [y for y in years if y in df.columns]
    if not present:
        df["last_year"] = None
        df["last_value"] = np.nan
        return df
    arr = df[present].to_numpy(copy=False)
    mask = ~np.isnan(arr)
    idx = mask.argmax(1)
    vals = arr[np.arange(len(df)), idx]
    yrs  = np.array(present, dtype=object)[idx]  # dtype=object: assignar None a un array '<U..' el convertiria en la cadena "None"
    none_mask = ~mask.any(1)
    vals[none_mask] = np.nan
    yrs[none_mask]  = None
    df["last_year"] = yrs
    df["last_value"] = vals
    return df

# Nota: retornen format anglosaxó a propòsit; st_metric els converteix a espanyol.
def fmt_int(x):  return "—" if pd.isna(x) else f"{int(round(float(x))):,}"
def fmt_pct(x):  return "—" if pd.isna(x) else f"{float(x):.2f}"+" %"

def get_year_val(df, vars_, year):
    if not year: return np.nan
    for v in vars_:
        row = df.loc[df["variable"]==v]
        if not row.empty and year in row.columns and pd.notnull(row.iloc[0][year]):
            return float(row.iloc[0][year])
    return np.nan

def get_year_val_wide(df, col, year):
    """Equivalent de get_year_val per a un DataFrame ample amb columna 'Fecha' (any)
    i una columna de dada per municipi (p. ex. DT_mun_y[f'poptottine_{mun}']), en
    lloc del format llarg amb columna 'variable'."""
    if not year or df is None or col not in df.columns:
        return np.nan
    row = df.loc[pd.to_numeric(df["Fecha"], errors="coerce") == int(year)]
    if not row.empty and pd.notnull(row.iloc[0][col]):
        return float(row.iloc[0][col])
    return np.nan

def latest_year_value(df, vars_, years):
    """(año, valor) más reciente con dato para vars_."""
    for y in years:
        v = get_year_val(df, vars_, y)
        if pd.notnull(v): return y, v
    return None, np.nan


def sum_age(year, groups, df_pob):
    s=0.0; ok=False
    for cand_es,cand_cat in groups:
        v=get_year_val(df_pob,[cand_es,cand_cat],year)
        if pd.notnull(v): s+=v; ok=True
    return s if ok else np.nan


TITOL_WEB = "Observatori del Sector APCE"
ICONA_WEB = """data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAMAAAAoLQ9TAAAA1VBMVEVHcEylpKR6eHaBgH9GREGenJxRT06op6evra2Qj49kYWCbmpqdnJyWlJS+vb1CPzyurKyHhYWMiYl7eXgOCgiPjY10cnJZV1WEgoKCgYB9fXt
    /fHyzsrGUk5OTkZGlo6ONioqko6OLioq7urqysbGdnJuurazCwcHLysp+fHx9fHuDgYGJh4Y4NTJcWVl9e3uqqalcWlgpJyacm5q7urrJyMizsrLS0tKIhoaMioqZmJiTkpKgn5+Bf36WlZWdnJuFg4O4t7e2tbXFxMR3dXTg39/T0dLqKxxpAAAAOHRSTlMA/WCvR6hq/
    v7+OD3U9/1Fpw+SlxynxXWZ8yLp+IDo2ufp9s3oUPII+jyiwdZ1vczEli7waWKEmIInp28AAADMSURBVBiVNczXcsIwEAVQyQZLMrYhQOjV1DRKAomKJRkZ+P9PYpCcfbgze+buAgDA5nf1zL8TcLNamssiPG/
    vt2XbwmA8Rykqton/XVZAbYKTSxzVyvVlPMc4no2KYhFaePvU8fDHmGT93i47Xh8ijPrB/0lTcA3lcGQO7otPmZJfgwhhoytPeKX5LqxOPA9i7oDlwYwJ3p0iYaEqWDdlRB2nkDjgJPA7nX0QaVq3kPGPZq/V6qUqt9BAmVaCUcqEdACzTBFCpcyvFfAAxgMYYVy1sTwAAAAASUVORK5CYII="""

st.set_page_config(
    page_title=TITOL_WEB,
    page_icon=ICONA_WEB,
    layout="wide"
)


@st.cache_resource(show_spinner=False)
def titol_a_la_pagina_inicial():
    """Mentre l'app no ha carregat, el navegador ensenya «Streamlit» (o «APP_Dades») i la icona de Streamlit. Canvia la
    pàgina inicial i la icona al servidor; a Windows (ordinadors de treball) no toca la instal·lació. Si no es pot
    escriure, no passa res."""
    if os.name == "nt":
        return
    try:
        from tornado.web import StaticFileHandler
        carpeta = Path(st.__file__).parent / "static"

        def _desa(fitxer, dades):
            temporal = fitxer.with_name(fitxer.name + ".tmp")
            temporal.write_bytes(dades)
            os.replace(temporal, fitxer)

        # La icona es canvia al fitxer: Streamlit torna a posar ./favicon.png mentre carrega.
        _desa(carpeta / "favicon.png", base64.b64decode("".join(ICONA_WEB.split()).split(",", 1)[1]))
        # També posa el nom del fitxer de l'app com a títol: el guió el manté fix.
        guio = (f"<script>(function(){{var t={json.dumps(TITOL_WEB)};new MutationObserver(function(){{"
                "if(document.title!==t)document.title=t}).observe(document.querySelector('title'),{childList:true})})()</script>")
        pagina = carpeta / "index.html"
        contingut = pagina.read_bytes()
        _desa(pagina, contingut.replace(b"<title>Streamlit</title>", f"<title>{TITOL_WEB}</title>{guio}".encode("utf-8")))
        StaticFileHandler.reset()  # Tornado recorda l'empremta dels fitxers antics
    except Exception:
        pass


titol_a_la_pagina_inicial()
def load_css_file(css_file_path):
    with open(css_file_path, encoding="utf-8") as f:
        return st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
load_css_file(CSS_FILE)

if "theme" not in st.session_state:
    st.session_state["theme"] = "light"
apply_theme_css(st.session_state["theme"])

# Àncora del principi de la pàgina (el botó flotant "tornar a dalt" hi apunta).
st.markdown('<div id="dalt"></div>', unsafe_allow_html=True)

# Switch clar/fosc (flotant, part superior dreta). L'àncora buida permet que
# el CSS trobi i posicioni NOMÉS aquest widget (mateix patró que menu-nav-anchor).
def _on_theme_toggle():
    st.session_state["theme"] = "dark" if st.session_state["_theme_switch"] else "light"


with open(LOGO_APCE_WEB, "rb") as f:
    data_uri = base64.b64encode(f.read()).decode("utf-8")
with open(LOGO_APCE_WEB_DARK, "rb") as f:
    data_uri_dark = base64.b64encode(f.read()).decode("utf-8")
logo_uri = data_uri_dark if st.session_state["theme"] == "dark" else data_uri
markdown = f"""
<div class="image-apce-container">
<img src="data:image/png;base64,{logo_uri}" alt="APCE Catalunya" class="image-apce">
</div>
"""

# Capçalera: una única targeta (barra de navegació moderna) amb el logo a l'esquerra
# i el menú a la dreta, en lloc del logo gran centrat amb el menú a sota. És el primer
# que veu qualsevol visitant, per això es tracta com una sola peça visual unificada
# (vora + fons + ombra), no dos elements solts un al costat de l'altre.
# Apartats de l'Estudi d'Oferta (segona fila de la capçalera).
OFERTA_PAGINES = (["Catalunya", "Municipis", "Districtes de Barcelona", "Mapa interactiu"] if OFERTA_ES_1S else
                  ["Catalunya", "Comarques", "Corones", "Municipis", "Districtes de Barcelona", "Mapa interactiu"])

st.markdown('<div class="header-card-anchor"></div>', unsafe_allow_html=True)
with st.container(border=True):
    # Tres zones iguals a banda i banda perquè el menú quedi al centre exacte de la targeta: logo, menú i interruptor clar/fosc.
    logo_col, menu_col, tema_col = st.columns([1, 4, 1], vertical_alignment="center")
    with logo_col:
        st.markdown(markdown, unsafe_allow_html=True)
    with tema_col:
        # Interruptor clar/fosc dins de la targeta, a l'extrem dret (abans flotava sobre la targeta i hi deixava una franja
        # buida a dalt). L'àncora buida permet que el CSS trobi i estilitzi NOMÉS aquest widget.
        st.markdown('<div class="theme-toggle-anchor"></div>', unsafe_allow_html=True)
        st.toggle(
            "🌙",
            value=(st.session_state["theme"] == "dark"),
            key="_theme_switch",
            on_change=_on_theme_toggle,
            help="Mode clar / fosc",
        )
    with menu_col:
        # Menú de navegació: un st.radio horitzontal estilitzat com a barra de pestanyes
        # (l'aspecte i el responsive es defineixen a main.css, secció "MENÚ DE NAVEGACIÓ").
        # En ser un element natiu de Streamlit, s'adapta sol a mòbils i pantalles petites,
        # a diferència del component extern option_menu (un iframe que deixava forats en blanc).
        # L'àncora buida permet que el CSS estilitzi NOMÉS aquest radio (i no els altres).
        st.markdown('<div class="menu-nav-anchor"></div>', unsafe_allow_html=True)
        # Aquesta llista ÉS el router: el bloc "if selected == 'Viabilitat Financera':"
        # només és abastable si el text hi consta. Per això n'hi ha prou de no afegir-lo
        # quan les seccions en proves estan apagades (vegeu SECCIONS_EN_PROVES).
        _seccions_menu = ["Indicadors Territorials", "Estudi d'Oferta Obra Nova", "Informe de Mercat i Sectorial"]
        if SECCIONS_EN_PROVES:
            _seccions_menu.append("Viabilitat Financera")
        selected_top = st.radio(
            "Menú principal",
            _seccions_menu,
            horizontal=True,
            label_visibility="collapsed",
        )

    # Segona fila de la targeta: els apartats de la secció triada. "Indicadors Territorials" agrupa els nivells geogràfics perquè
    # el menú principal no s'ompli d'entrades; els blocs "if selected == ...:" de cada nivell llegeixen `selected`.
    selected = selected_top
    if selected_top == "Indicadors Territorials":
        st.markdown('<div class="indicadors-menu-anchor"></div>', unsafe_allow_html=True)
        selected = st.radio(
            "Indicadors territorials",
            ["Espanya", "Catalunya", "Comarques", "Municipis", "Districtes de Barcelona", "Mapa interactiu"],
            horizontal=True,
            label_visibility="collapsed",
            key="indicadors_territorials_menu",
        )
    elif selected_top == "Estudi d'Oferta Obra Nova":
        st.markdown('<div class="oferta-menu-anchor"></div>', unsafe_allow_html=True)
        oferta_selected = st.radio("Secció", OFERTA_PAGINES, horizontal=True, label_visibility="collapsed", key="oferta_menu")

# Catalunya amb una província o un àmbit triat al desplegable de territori: es pinta la fitxa d'aquest territori.
if selected == "Catalunya" and territori_triat("provambit_territori") != TOT_CATALUNYA:
    selected = "Províncies i àmbits"

#Trimestre lloguer. Única variable que introduce 0s en lugar de NaNs
max_trim_lloguer = f"{CURRENT_YEAR_LIMIT}-12-31"
date_max_hipo_aux = f"{CURRENT_YEAR_LIMIT}-12-31"
date_max_ciment_aux = f"{CURRENT_YEAR_LIMIT}-12-31"
date_max_euribor = f"{CURRENT_YEAR_LIMIT}-12-31"
date_max_ipc = f"{CURRENT_YEAR_LIMIT}-12-31"


def _neteja_periodes_no_publicats(df, date_col="Fecha"):
    """Alguns indicadors arriben amb 0 en lloc de NaN als períodes que encara no
    s'han publicat. El cas conegut són els contractes de lloguer (trvivalq_*): el
    2026T2 valia 0 a 59 de 59 territoris, 960 de 960 municipis i 85 de 85
    districtes -- literalment cap no en tenia dada. Sense netejar-ho, la línia de
    contractes queia en picat fins a zero (a sis gràfics de pantalla i al del PDF
    de l'informe de mercat) i, a més, last_closed_year() comptava aquell 0 com a
    dada: quan el tall de dades arribés a un quart trimestre, donaria el 2026 per
    any tancat amb un sol trimestre real de contractes.

    Un període es considera NO publicat per a una família d'indicador (el prefix
    abans del primer "_", o sigui totes les seves geografies alhora) quan:
      a) cap columna de la família no hi té cap valor diferent de 0, i
      b) no hi ha cap període POSTERIOR amb dada per a aquesta família.

    Les dues condicions juntes són el que ho distingeix d'un zero real, cosa que
    una simple "ratxa de zeros al final" no podria garantir: un municipi que de
    veritat no tingui cap contracte un trimestre no arrossega els altres 959, i un
    zero real de tota una categoria (les qualificacions d'HPO poc freqüents, on
    que tot Espanya estigui a zero un mes és cert) té períodes amb dada després.

    Només s'examinen les famílies el darrer període de les quals és un 0 explícit,
    que és exactament com es manifesta el problema. Això ho fa 15 vegades més
    ràpid (234 ms en lloc de 3,4 s, amb les 9.644 columnes de DT_mun) a canvi de
    deixar fora dues famílies d'HPO de lloguer que l'app no fa servir enlloc."""
    if df.empty:
        return df
    df = df.sort_values(date_col)
    numeriques = [c for c in df.select_dtypes(include=[np.number]).columns
                  if c not in (date_col, "Trimestre", "Data", "index")]
    if not numeriques:
        return df
    darrera = df.iloc[-1][numeriques].to_numpy(dtype="float64", na_value=np.nan)
    candidates = {c.split("_", 1)[0] for c, v in zip(numeriques, darrera) if v == 0}
    if not candidates:
        return df

    cols = [c for c in numeriques if c.split("_", 1)[0] in candidates]
    valors = df[cols].to_numpy(dtype="float64", na_value=np.nan)
    _, idx_fam = np.unique(np.array([c.split("_", 1)[0] for c in cols]), return_inverse=True)

    te_dada = ~np.isnan(valors) & (valors != 0)
    per_familia = np.zeros((valors.shape[0], idx_fam.max() + 1), dtype=bool)
    np.logical_or.at(per_familia.T, idx_fam, te_dada.T)          # OR de tota la família
    te_alguna_dada = per_familia.any(axis=0)
    ultim_amb_dada = per_familia.shape[0] - 1 - np.argmax(per_familia[::-1], axis=0)

    files = np.arange(valors.shape[0])[:, None]
    a_buidar = ((files > ultim_amb_dada[idx_fam][None, :])
                & te_alguna_dada[idx_fam][None, :]
                & ~np.isnan(valors))
    if not a_buidar.any():
        return df
    valors[a_buidar] = np.nan
    df = df.copy()
    df[cols] = valors
    return df


def _neteja_trimestres_incomplets(df_trim, df_mensual, date_col="Fecha"):
    """Descarta l'últim trimestre d'una columna quan la font mensual encara no
    n'ha publicat els tres mesos.

    Les sèries trimestrals de producció s'obtenen agregant la font mensual, i
    l'agregació suma els mesos que hi ha. Quan la font va per febrer, el 2026T1
    arriba amb dos mesos de tres: els habitatges iniciats a Espanya valien 24.991
    en lloc dels ~36.000 d'un trimestre sencer, el gràfic trimestral queia en
    picat i la targeta de l'any en curs comparava aquell tros de trimestre amb el
    1T sencer de l'any anterior (-30,78% en lloc del +9,26% real de gener-febrer
    contra gener-febrer).

    No cal cap llista escrita a mà: la columna es diu igual a les dues taules, o
    sigui que es pot comptar quants mesos té el seu últim trimestre. Només es
    toca la CUA -- el trimestre s'ha de ser alhora l'últim amb dada mensual i
    l'últim amb dada trimestral --, així no es toca res de l'històric encara que
    una sèrie mensual antiga tingui forats o s'hagi discontinuat.

    Les columnes que només són trimestrals (compravendes, preus...) no hi passen:
    la font ja les publica per trimestres sencers."""
    if df_trim.empty or df_mensual.empty or date_col not in df_trim.columns:
        return df_trim
    reservades = (date_col, "Trimestre", "Data", "index")
    cols = [c for c in df_trim.columns
            if c not in reservades and c in df_mensual.columns
            and np.issubdtype(df_trim[c].dtype, np.number)
            and np.issubdtype(df_mensual[c].dtype, np.number)]
    if not cols:
        return df_trim

    mensual = df_mensual.sort_values(date_col)
    data_m = pd.to_datetime(mensual[date_col])
    clau_m = (data_m.dt.year * 4 + data_m.dt.quarter).to_numpy()
    te_m = mensual[cols].notna().to_numpy()
    if not te_m.any():
        return df_trim
    # últim mes amb dada de cada columna i quants mesos té el seu trimestre
    hi_ha_m = te_m.any(axis=0)
    ultim_m = te_m.shape[0] - 1 - np.argmax(te_m[::-1], axis=0)
    clau_ultim = clau_m[ultim_m]
    n_mesos = np.zeros(len(cols), dtype=int)
    for clau in np.unique(clau_ultim[hi_ha_m]):
        n_mesos[clau_ultim == clau] = te_m[clau_m == clau].sum(axis=0)[clau_ultim == clau]
    incomplet = hi_ha_m & (n_mesos < 3)
    if not incomplet.any():
        return df_trim

    data_q = pd.to_datetime(df_trim[date_col])
    clau_q = (data_q.dt.year * 4 + data_q.dt.quarter).to_numpy()
    te_q = df_trim[cols].notna().to_numpy()
    hi_ha_q = te_q.any(axis=0)
    ultim_q = te_q.shape[0] - 1 - np.argmax(te_q[::-1], axis=0)
    # només si aquell trimestre incomplet és també l'últim que la taula trimestral
    # té per a aquesta columna: és una neteja de cua, mai de l'històric
    a_buidar = incomplet & hi_ha_q & (clau_q[ultim_q] == clau_ultim)
    if not a_buidar.any():
        return df_trim
    df_trim = df_trim.copy()
    valors = df_trim[cols].to_numpy(dtype="float64", na_value=np.nan)
    valors[ultim_q[a_buidar], np.flatnonzero(a_buidar)] = np.nan
    df_trim[cols] = valors
    return df_trim


# Trimestres en què el desglossament per tipologia de la font no suma el total (vegeu Dades/DADES.md): es deixa buit i es conserva el
# total. El 4T 2017 dels iniciats porta sumat el 3T. Els trams de superfície d'aquests trimestres sí que quadren.
_TIPOLOGIES_DUBTOSES_MUN = {"iniviv": ["2017T3", "2017T4"], "finviv": ["2016T2", "2016T3"]}
_TIPOLOGIES_DUBTOSES_TERR = {"finviv": ["2014T2", "2014T3"]}


def _buida_tipologies_dubtoses(df, trimestres, geo=None):
    for prefix, quins in trimestres.items():
        sufix = re.escape(geo) if geo else r"(?!\d+m2_).+"
        patro = re.compile(rf"{prefix}_(uni|pluri|block|detach|iso)_{sufix}$")
        cols = [c for c in df.columns if patro.match(c)]
        df[cols] = df[cols].mask(df["Trimestre"].isin(quins))
    return df


@st.cache_data(show_spinner=False)
def import_data(trim_limit, month_limit):
    with open(DATA_FILE_SIMPLE, 'r', encoding="utf-8") as outfile:
        list_of_df = [pd.DataFrame.from_dict(item) for item in json.loads(outfile.read())]
    DT_terr= list_of_df[0].copy()
    DT_mun= list_of_df[1].copy()
    DT_mun_aux= list_of_df[2].copy()
    DT_mun_aux2= list_of_df[3].copy()
    DT_mun_aux3= list_of_df[4].copy()
    DT_dis= list_of_df[5].copy()
    DT_terr_y= list_of_df[6].copy()
    DT_mun_y= list_of_df[7].copy()
    DT_mun_y_aux= list_of_df[8].copy()
    DT_mun_y_aux2= list_of_df[9].copy()
    DT_mun_y_aux3= list_of_df[10].copy()
    DT_dis_y= list_of_df[11].copy()
    DT_monthly= list_of_df[12].copy()
    # Les taules trimestrals porten la data com a text amb hora ("2026-12-31 00:00:00")
    # i tota l'app la compara com a text amb dates sense hora ("2026-12-31"). Amb
    # l'hora, l'últim dia de l'any quedava per sobre del límit i el 4T de l'any en
    # curs no sortia enlloc, encara que la font ja l'hagués publicat (els costos de
    # construcció del 4T 2026 es quedaven fora). Es treu l'hora un sol cop aquí.
    for _df in (DT_terr, DT_mun, DT_mun_aux, DT_mun_aux2, DT_mun_aux3, DT_dis):
        _df["Fecha"] = _df["Fecha"].astype(str).str[:10]
    DT_monthly["Fecha"] = DT_monthly["Fecha"].astype("datetime64[ns]")
    maestro_mun= list_of_df[13].copy()
    # El mestre assigna la província per comarques i deixa tota la Cerdanya a Lleida, però Puigcerdà i Llívia són de la
    # província de Girona (codi INE 17). «Província_comarca» conserva l'assignació per comarques, que és la que fa servir el
    # filtre de la comparativa de comarques (si no, la Cerdanya hi sortiria a totes dues províncies).
    maestro_mun["Província_comarca"] = maestro_mun["Província"]
    maestro_mun.loc[pd.to_numeric(maestro_mun["Codi"], errors="coerce").isin([17141, 17094]), "Província"] = "Girona"
    maestro_dis= list_of_df[14].copy()

    # ---- DT_indicadors_demanda_potencial.json: censo_2021, censo_2021_dis,
    # rentaneta_mun, rentaneta_dis, idescat_muns, df_mun_idescat, df_pob_ine ----
    with open(DATA_FILE_DEMANDA_POTENCIAL, "r", encoding="utf-8") as outfile:
        list_dp = json.load(outfile)
    df_dp = pd.DataFrame(list_dp).set_index("Fecha")
    df_dp.index = df_dp.index.astype(int)

    mun_raw_names = {k[len("estrangers_"):] for k in df_dp.columns if k.startswith("estrangers_")}
    mun_lookup = _build_name_lookup_dp(mun_raw_names, maestro_mun["Municipi"].astype(str), MUN_ALIAS_DP)
    dis_raw_names = {k[len("rentahogar_"):] for k in df_dp.columns if k.startswith("rentahogar_")}
    dis_lookup = _build_name_lookup_dp(dis_raw_names, maestro_dis["Districte"].astype(str), {})
    # Un refresc de dades amb un nom no reconciliable ha de fallar de forma VISIBLE, però
    # controlada: amb "assert" l'app petava amb un traceback cru davant l'usuari (i, executant
    # amb python -O, la comprovació desapareixia del tot). El missatge diu quins noms fallen.
    _falten_mun = set(maestro_mun["Municipi"].astype(str)) - set(mun_lookup.values())
    if _falten_mun:
        st.error(f"DT_indicadors_demanda_potencial.json: falten municipis del maestro al mapeig de noms ({len(_falten_mun)}): {sorted(_falten_mun)[:10]}")
        st.stop()
    _falten_dis = set(maestro_dis["Districte"].astype(str)) - set(dis_lookup.values())
    if _falten_dis:
        st.error(f"DT_indicadors_demanda_potencial.json: falten districtes del maestro al mapeig de noms ({len(_falten_dis)}): {sorted(_falten_dis)[:10]}")
        st.stop()

    row21 = df_dp.loc[2021]
    # El cens de l'INE ve amb els noms oficials de l'INE ("Castell-Platja d'Aro"), que no
    # sempre són els de la resta de columnes del JSON ("Castell d'Aro, Platja d'Aro i
    # s'Agaró", que és el que ha fet servir mun_lookup). El nom del cens es resol a part,
    # amb els mateixos alies; sense això aquests municipis sortien amb tot el cens a NaN.
    c21_raw_names = {k[len("c21propietat_"):] for k in df_dp.columns if k.startswith("c21propietat_")}
    c21_raw_per_canon = {canon: raw for raw, canon in _build_name_lookup_dp(
        c21_raw_names, maestro_mun["Municipi"].astype(str), MUN_ALIAS_DP).items()}
    censo_2021_rows = []
    for raw, canon in mun_lookup.items():
        def _g(prefix, _raw=c21_raw_per_canon.get(canon, raw)):
            return row21.get(f"{prefix}_{_raw}", np.nan)
        pobtot = _g("c21poblaciototal")
        tinenca = _g("c21tinencatotal")
        censo_2021_rows.append({
            "Municipi": canon,
            "1": _g("c21hogar1"), "2": _g("c21hogar2"), "3": _g("c21hogar3"),
            "4": _g("c21hogar4"), "5 o més": _g("c21hogar5mes"),
            "Tamaño_hogar_frecuente": _g("c21hogarfrequent"),
            "Tamaño medio del hogar": _g("c21midallar"),
            "Perc_extranjera": _g("c21estrangersc21") / pobtot * 100 if pd.notnull(pobtot) else np.nan,
            "Porc_Edu_superior": _g("c21edusuperior") / pobtot * 100 if pd.notnull(pobtot) else np.nan,
            "Perc_propiedad": _g("c21propietat") / tinenca * 100 if pd.notnull(tinenca) else np.nan,
            "Perc_alquiler": _g("c21lloguer") / tinenca * 100 if pd.notnull(tinenca) else np.nan,
            "Perc_noprincipales_y": _g("c21noprincipals") / tinenca * 100 if pd.notnull(tinenca) else np.nan,
            "Edad media": _g("c21edathabitatge"),
            "Superficie media": _g("c21superfmitjana"),
        })
    censo_2021 = pd.DataFrame(censo_2021_rows)

    censo_2021_dis_rows = []
    for raw, canon in dis_lookup.items():
        def _g(prefix, _raw=raw):
            return row21.get(f"{prefix}_{_raw}", np.nan)
        noprinc_frac = _g("c21percnoprincipals")
        censo_2021_dis_rows.append({
            "Distrito": canon,
            "1": _g("c21hogar1"), "2": _g("c21hogar2"), "3": _g("c21hogar3"),
            "4": _g("c21hogar4"), "5 o més": _g("c21hogar5mes"),
            "Perc_extranjera": _g("c21percextrangera"),
            "Tamaño medio del hogar": _g("c21midallar"),
            "Perc_edusuperior": _g("c21percedusuperior"),
            "Perc_propiedad": _g("c21percpropietat"),
            "Perc_alquiler": _g("c21perclloguer"),
            "Perc_noprincipales": noprinc_frac * 100 if pd.notnull(noprinc_frac) else np.nan,
            "Edad media": _g("c21edathabitatge"),
            "Superficie Media": _g("c21superfmitjana"),
        })
    censo_2021_dis = pd.DataFrame(censo_2021_dis_rows)

    rentaneta_mun = _extract_wide_dp(df_dp, "rendaneta", mun_lookup)
    rentaneta_mun.columns = [c.replace("rendaneta_", "rentanetahogar_", 1) for c in rentaneta_mun.columns]
    rentaneta_mun = rentaneta_mun.reset_index().rename(columns={"Fecha": "Año"})

    rentaneta_dis = _extract_wide_dp(df_dp.loc[2015:2021], "rentahogar", dis_lookup)
    rentaneta_dis = rentaneta_dis.reset_index().rename(columns={"Fecha": "Año"})

    quota_integra = _extract_wide_dp(df_dp, "IBI_Quota_integra", mun_lookup)
    quota_integra.columns = [c.replace("IBI_Quota_integra_", "", 1) for c in quota_integra.columns]
    nombre_rebuts = _extract_wide_dp(df_dp, "IBI_Nombre_rebuts", mun_lookup)
    nombre_rebuts.columns = [c.replace("IBI_Nombre_rebuts_", "", 1) for c in nombre_rebuts.columns]
    idescat_muns = quota_integra.div(nombre_rebuts)
    idescat_muns.columns = [f"IBI_quota_{c}" for c in idescat_muns.columns]
    idescat_muns = idescat_muns.reset_index().rename(columns={"Fecha": "Any"})

    df_mun_idescat = _melt_long_dp(df_dp, IDESCAT_PREFIX_MAP_DP, mun_lookup)
    df_pob_ine = _melt_long_dp(df_dp, POB_INE_PREFIX_MAP_DP, mun_lookup)

    DT_monthly = DT_monthly[DT_monthly["Fecha"]<=month_limit]
    DT_terr = DT_terr[DT_terr["Fecha"]<=trim_limit]
    DT_mun = DT_mun[DT_mun["Fecha"]<=trim_limit]
    DT_mun_aux = DT_mun_aux[DT_mun_aux["Fecha"]<=trim_limit]
    DT_mun_aux2 = DT_mun_aux2[DT_mun_aux2["Fecha"]<=trim_limit]
    DT_mun_aux3 = DT_mun_aux3[DT_mun_aux3["Fecha"]<=trim_limit]
    DT_mun_pre = pd.merge(DT_mun, DT_mun_aux, how="left", on=["Trimestre","Fecha"])
    DT_mun_pre2 = pd.merge(DT_mun_pre, DT_mun_aux2, how="left", on=["Trimestre","Fecha"])
    DT_mun_def = pd.merge(DT_mun_pre2, DT_mun_aux3, how="left", on=["Trimestre","Fecha"])
    mun_list_aux = list(map(str, maestro_mun.loc[maestro_mun["ADD"] == "SI", "Municipi"].tolist()))
    # El nom del municipi va sempre al final del nom de columna ("iniviv_uni_50m2_Manresa"),
    # per això es compara el SUFIX exacte i no una subcadena: amb "mun in col" 13 municipis
    # ADD=SI que són subcadena d'un altre (Ripoll->Ripollet, Vic->Sant Vicenç de Torelló,
    # Balaguer->Alòs de Balaguer...) colaven ~1.000 columnes de municipis no seguits.
    mun_set = set(mun_list_aux)
    DT_mun_def = DT_mun_def[[col for col in DT_mun_def.columns if col in ("Trimestre", "Fecha") or col.rsplit("_", 1)[-1] in mun_set]]
    DT_dis = DT_dis[DT_dis["Fecha"]<=trim_limit]
    DT_mun_y_pre = pd.merge(DT_mun_y, DT_mun_y_aux, how="left", on="Fecha")
    DT_mun_y_pre2 = pd.merge(DT_mun_y_pre, DT_mun_y_aux2, how="left", on="Fecha")
    DT_mun_y_def = pd.merge(DT_mun_y_pre2, DT_mun_y_aux3, how="left", on="Fecha")    
    DT_mun_y_def = DT_mun_y_def[[col for col in DT_mun_y_def.columns if col in ("Trimestre", "Fecha") or col.rsplit("_", 1)[-1] in mun_set]]

    # Els períodes encara no publicats han d'arribar com a NaN i no com a 0 (vegeu
    # _neteja_periodes_no_publicats). Es fa aquí, dins de la funció cachejada i
    # després del tall de dates, perquè tot el que llegeix aquestes taules -- els
    # gràfics de pantalla, els del PDF, les taules, els Excel, les targetes i
    # last_closed_year -- vegi exactament el mateix. Les taules anuals no hi
    # passen: el seu valor de l'any en curs és una acumulació parcial real, no un
    # zero de farciment, i qui decideix si l'any compta com a tancat és
    # last_closed_year mirant la taula trimestral, que sí que queda neta.
    DT_monthly = _neteja_periodes_no_publicats(DT_monthly)
    DT_terr = _neteja_periodes_no_publicats(DT_terr)
    DT_mun_def = _neteja_periodes_no_publicats(DT_mun_def)
    DT_dis = _neteja_periodes_no_publicats(DT_dis)

    # I, del mateix ordre de problema: un trimestre que la font mensual encara no
    # ha acabat de publicar arriba amb dos mesos de tres i sembla una caiguda.
    DT_terr = _neteja_trimestres_incomplets(DT_terr, DT_monthly)
    DT_mun_def = _neteja_trimestres_incomplets(DT_mun_def, DT_monthly)
    DT_dis = _neteja_trimestres_incomplets(DT_dis, DT_monthly)
    DT_mun_def = _buida_tipologies_dubtoses(DT_mun_def, _TIPOLOGIES_DUBTOSES_MUN)
    DT_terr = _buida_tipologies_dubtoses(DT_terr, _TIPOLOGIES_DUBTOSES_TERR, "Segrià")

    return([DT_monthly, DT_terr, DT_terr_y, DT_mun_def, DT_mun_y_def, DT_dis, DT_dis_y, maestro_mun, maestro_dis, censo_2021, rentaneta_mun, censo_2021_dis, rentaneta_dis, idescat_muns, df_mun_idescat, df_pob_ine, DT_mun_y])
import_data = auto_spinner(import_data)
# El tall és per any sencer: abans hi havia el mes escrit a mà (-05-01, després
# -07-01) i calia editar-lo cada trimestre per amagar els períodes que la font
# encara no ha publicat. Ara d'això se n'encarreguen soles
# _neteja_periodes_no_publicats() (els 0 de farciment passen a NaN) i
# _sense_cua_buida() (les files finals sense cap dada es descarten), així que
# només cal actualitzar CURRENT_YEAR_LIMIT un cop l'any. Comprovat que amb el
# retall de cua posat les 66 taules de secció acaben igual de netes amb un tall
# que amb l'altre, i que només 4 canvien d'últim període (Euríbor, tipus
# d'hipoteques i costos, que publiquen abans que la resta).
DT_monthly, DT_terr, DT_terr_y, DT_mun, DT_mun_y, DT_dis, DT_dis_y, maestro_mun, maestro_dis, censo_2021, rentaneta_mun, censo_2021_dis, rentaneta_dis, idescat_muns, df_mun_idescat, df_pob_ine, DT_mun_y_all = import_data(f"{CURRENT_YEAR_LIMIT}-12-31", f"{CURRENT_YEAR_LIMIT}-12-31")


# ========== ESTUDI D'OFERTA DE NOVA CONSTRUCCIÓ (font: Atlas) ==========
# Única font: DATA_FILE_ATLAS_OFERTA, períodes ATLAS_PERIODES
# ("2025_H1", "2026_H1"). Substitueix l'antic proveïdor (fulls històrics 2019-2025 +
# maestro_estudi), ja no disponible.

# L'Atlas escriu l'article davant ("El Masnou", "L'Hospitalet de Llobregat") i el maestro al
# final ("Masnou, el", "Hospitalet de Llobregat, l'"); dos municipis tenen, a més, un nom
# diferent. Sense això, 15 municipis ADD=SI (El Masnou, L'Hospitalet, La Garriga...)
# no trobaven la seva oferta a la fitxa del municipi ni a l'informe PDF.
ATLAS_ALIAS_MAESTRO = {
    "castell-platja d'aro": "Castell d'Aro, Platja d'Aro i s'Agaró",
    "sant carles de la ràpita": "Ràpita, la",
}


def _nom_maestro_des_d_atlas(nom, noms_maestro):
    """El nom que té al maestro el municipi que l'Atlas anomena `nom`; si no es reconeix,
    es deixa tal com és (aquell municipi simplement no sortirà a les fitxes)."""
    if nom in noms_maestro:
        return nom
    alies = ATLAS_ALIAS_MAESTRO.get(str(nom).casefold())
    if alies in noms_maestro:
        return alies
    m = re.match(r"^(Els|Les|El|La)\s+(.+)$", str(nom)) or re.match(r"^(L')(.+)$", str(nom))
    if m:
        candidat = f"{m.group(2)}, {m.group(1).lower()}"
        if candidat in noms_maestro:
            return candidat
    return nom


@st.cache_data(show_spinner=False)
def _carrega_estudi_oferta_atlas():
    """Llegeix el JSON de l'Atlas (10x més ràpid que l'Excel equivalent) i el redueix a format
    llarg (Any, Municipi, Tipologia, Variable, Valor) — mateix esperit que construir_df_final()
    d'Estudi_oferta_atlas.py, però restringit al nivell de municipi (únic nivell que necessita
    aquesta app)."""
    df = pd.read_json(DATA_FILE_ATLAS_OFERTA)
    df = df[df["period_id"].isin(ATLAS_PERIODES)].copy()
    df["Any"] = pd.to_numeric(df["any"], errors="coerce").astype("Int64")
    df["Municipi"] = df["municipality"].astype("string").str.strip()
    _noms_maestro = set(maestro_mun["Municipi"].astype(str))
    df["Municipi"] = df["Municipi"].map(lambda n: _nom_maestro_des_d_atlas(n, _noms_maestro) if pd.notna(n) else n).astype("string")
    df["TIPOG"] = np.where(
        df["clase_vivienda"].astype("string").str.lower().eq("unifamiliar"),
        "HABITATGES UNIFAMILIARS", "HABITATGES PLURIFAMILIARS"
    )
    df["Preu mitjà"] = pd.to_numeric(df["price"], errors="coerce")
    df["Preu m2 útil"] = pd.to_numeric(df["price_m2_util"], errors="coerce")
    df["Superfície útil"] = pd.to_numeric(df["useful_size"], errors="coerce")
    df = df.dropna(subset=["Municipi", "Any"])

    variables = [
        ("Unitats", lambda g: float(len(g))),
        ("Superfície mitjana (m² útils)", lambda g: g["Superfície útil"].mean()),
        ("Preu mitjà de venda de l'habitatge (€)", lambda g: g["Preu mitjà"].mean()),
        ("Preu de venda per m² útil (€)", lambda g: g["Preu m2 útil"].mean()),
    ]
    tipologies = {
        "TOTAL HABITATGES": None,
        "HABITATGES UNIFAMILIARS": "HABITATGES UNIFAMILIARS",
        "HABITATGES PLURIFAMILIARS": "HABITATGES PLURIFAMILIARS",
    }

    files = []
    for (any_estudi, municipi), grup_mun in df.groupby(["Any", "Municipi"]):
        for tip_label, tip_filtre in tipologies.items():
            grup = grup_mun if tip_filtre is None else grup_mun[grup_mun["TIPOG"] == tip_filtre]
            if grup.empty:
                continue
            for var_label, func in variables:
                files.append({
                    "Any": int(any_estudi), "Municipi": municipi, "Tipologia": tip_label,
                    "Variable": var_label, "Valor": func(grup),
                })
    return pd.DataFrame(files)


@st.cache_data(show_spinner=False)
def table_mun_oferta(Municipi, any_ini, any_fin):
    """Taula per a la UI (es mostra amb .to_html()): files=Any, columnes=(Tipologia, Variable)."""
    df_est = _carrega_estudi_oferta_atlas()
    d = df_est[(df_est["Municipi"] == Municipi) & (df_est["Any"] >= any_ini) & (df_est["Any"] <= any_fin)]
    if d.empty:
        return pd.DataFrame()
    taula = d.pivot(index="Any", columns=["Tipologia", "Variable"], values="Valor")
    taula = taula.sort_index(axis=1, level=[0, 1]).round(0)
    return taula.apply(lambda col: col.map(lambda x: "" if pd.isna(x) else f"{x:,.0f}".replace(",", ".")))


@st.cache_data(show_spinner=False)
def table_mun_oferta_aux(Municipi, anys):
    """Llista de 3 taules (Total, Unifamiliars, Plurifamiliars) per al PDF: files=Variable,
    columnes=un any per columna (comparativa entre anys). Valors numèrics: el format
    espanyol final l'aplica _styled_table_from_df en construir la taula del PDF."""
    df_est = _carrega_estudi_oferta_atlas()
    d = df_est[(df_est["Municipi"] == Municipi) & (df_est["Any"].isin(anys))]
    resultats = []
    for tip in ["TOTAL HABITATGES", "HABITATGES UNIFAMILIARS", "HABITATGES PLURIFAMILIARS"]:
        sub = d[d["Tipologia"] == tip]
        taula = sub.pivot(index="Variable", columns="Any", values="Valor").round(0)
        taula.columns = [str(c) for c in taula.columns]
        resultats.append(taula.reset_index())
    return resultats


@st.cache_data(show_spinner=False)
def _build_comp_df_oferta_propers(municipis_ordered, any_estudi, tipologia="TOTAL HABITATGES"):
    """Taula ampla (1 columna per municipi) de l'Estudi d'Oferta (Atlas) per a UN any i
    UNA tipologia: files=Variable (Unitats, Superfície mitjana, Preu mitjà, Preu per m²),
    columnes=municipis_ordered (només els que tinguin dada), sense columna de comparativa
    — mateix esperit que _build_comp_df_wide però amb dades de l'Atlas en comptes de
    DT_mun/DT_terr."""
    df_est = _carrega_estudi_oferta_atlas()
    d = df_est[
        (df_est["Any"] == any_estudi)
        & (df_est["Tipologia"] == tipologia)
        & (df_est["Municipi"].isin(municipis_ordered))
    ]
    if d.empty:
        return pd.DataFrame()
    taula = d.pivot(index="Variable", columns="Municipi", values="Valor")
    cols = [m for m in municipis_ordered if m in taula.columns]
    taula = taula[cols].round(0)
    return taula.apply(lambda col: col.map(lambda x: "" if pd.isna(x) else f"{x:,.0f}".replace(",", ".")))


def _viab_atlas_preu_oferta(municipi, df_est):
    """Preu de venda per m² útil (€), nombre d'habitatges en oferta i any del darrer període
    de l'Estudi d'Oferta d'obra nova (Atlas) per al municipi donat (tipologia TOTAL HABITATGES).
    Retorna (preu_m2, unitats, any_periode); preu_m2 és None si no hi ha dades del municipi."""
    if df_est.empty:
        return None, 0, None
    any_periode = int(df_est["Any"].max())
    d = df_est[(df_est["Municipi"] == municipi) & (df_est["Any"] == any_periode) & (df_est["Tipologia"] == "TOTAL HABITATGES")]
    if d.empty:
        return None, 0, any_periode
    unitats_serie = d.loc[d["Variable"] == "Unitats", "Valor"]
    preu_serie = d.loc[d["Variable"] == "Preu de venda per m² útil (€)", "Valor"]
    unitats = int(unitats_serie.iloc[0]) if not unitats_serie.empty and pd.notna(unitats_serie.iloc[0]) else 0
    preu_m2 = float(preu_serie.iloc[0]) if not preu_serie.empty and pd.notna(preu_serie.iloc[0]) else None
    return preu_m2, unitats, any_periode


# IMPORTANT — Les funcions tidy_* NO es cachegen: reben els DataFrames grans
# (DT_terr, DT_mun, DT_monthly...) i es criden diverses vegades per rerun. Fer el
# hash d'aquests frames per a la clau de la memòria cau costa ~200 ms per crida,
# mentre que el càlcul (filtrar/renombrar) és ~1 ms. Cachejar-les alentiria molt
# l'app (mesurat: fins a 500× més lent). Es deixen sense decorador expressament.
def tidy_Catalunya_m(data_ori, columns_sel, fecha_ini, fecha_fin, columns_output):
    output_data = data_ori[["Fecha"] + columns_sel][(data_ori["Fecha"]>=fecha_ini) & (data_ori["Fecha"]<=fecha_fin)]
    output_data.columns = ["Fecha"] + columns_output
    output_data["Month"] = output_data['Fecha'].dt.month
    # dropna() sencer descartava el mes SENCER si NOMÉS una de les columnes
    # demanades no hi tenia dada. Quan es demanen dues sèries que no comencen el
    # mateix mes (p. ex. Mercat laboral: l'atur registrat des del 2008 i els
    # afiliats des del 2012), la més antiga perdia tot el seu històric anterior
    # perquè l'altra encara no existia. Ara només es descarta el mes si TOTES
    # les columnes demanades hi falten (columns_output[0] és "Data", una còpia
    # de Fecha que mai és NaN i no ha de comptar).
    output_data = output_data.dropna(how="all", subset=columns_output[1:])
    if output_data.empty:
        return output_data.drop(["Data", "Month"], axis=1)
    output_data = output_data[(output_data["Month"]<=output_data['Month'].iloc[-1])]
    return(output_data.drop(["Data", "Month"], axis=1))

def _sense_cua_buida(df):
    """Descarta les files del final que no tenen cap dada a cap columna de valor.

    Els períodes que encara no s'han publicat arriben al JSON com a fila buida.
    Si no es treuen, es propaguen a tot arreu: columnes de guions a les taules i,
    sobretot, espai mort a la dreta dels gràfics, perquè l'eix continua tenint la
    categoria encara que no hi hagi cap punt. Mesurat a la web desplegada: 5 dels
    8 gràfics de Catalunya/Producció acabaven amb dues categories buides (l'eix
    arribava al 2026T2 i l'últim punt amb dada era el 2025T4).

    És també el que permet deixar de retallar les dades per mes a import_data():
    un cop les cues buides es descarten soles, el tall pot ser per any sencer."""
    valor = [c for c in df.columns if c not in ("Data", "Fecha", "Trimestre", "Any")]
    if df.empty or not valor:
        return df
    te_dada = df[valor].notna().any(axis=1).to_numpy()
    if not te_dada.any():
        return df
    return df.iloc[:int(np.nonzero(te_dada)[0][-1]) + 1]


def _nomes_anys_publicats(df_anual, df_font, prefix):
    """Treu de la taula anual els anys que la FONT encara no ha publicat sencers.

    La taula anual de la font porta una fila per a l'any en curs amb els
    trimestres que hi hagi. Com que indicator_year() decideix si un any està
    tancat mirant justament si hi ha fila a la taula anual, amb aquella fila es
    creuria que l'any està tancat i calcularia la variació contra l'any anterior
    SENCER: un trimestre del 2026 contra els quatre del 2025. Mesurat als 208
    municipis amb targeta de preus, 8,87 punts d'error de mitjana, 179 amb més de
    2 punts i 32 amb el signe canviat (Anglès, -4,91% quan és +33,54%).

    Un any està publicat quan la font n'ha tret els QUATRE trimestres, mirant-ho
    a tota la família d'indicador (totes les geografies del mateix prefix) i no a
    la columna concreta: si a un municipi petit li falta un trimestre per manca
    de mostra però aquell trimestre existeix per als altres, l'any sí que està
    publicat i el seu valor anual es calcula amb els trimestres que tingui. Són
    dues coses diferents que no s'han de confondre: "encara no ha sortit" i "no
    hi ha prou transaccions per publicar-ho". Comprovat: dels 212 municipis, cap
    no perd cap any tancat, i els 5 amb el 2025 incomplet (Alcover, Bescanó,
    Cassà de la Selva, Celrà i Cervelló) el conserven."""
    if df_anual is None or df_anual.empty or df_font is None or "Trimestre" not in getattr(df_font, "columns", []):
        return df_anual
    cols = [c for c in df_font.columns if c.startswith(prefix)]
    if not cols:
        return df_anual
    valors = df_font[cols]
    te_dada = (valors.notna() & (valors != 0)).any(axis=1)
    trimestres = df_font.loc[te_dada, "Trimestre"].astype(str)
    if trimestres.empty:
        return df_anual
    per_any = trimestres.groupby(trimestres.str[:4]).nunique()
    sencers = [a for a, n in per_any.items() if n >= 4]
    if not sencers:
        return df_anual
    return df_anual[df_anual.index.astype(str) <= max(sencers)]


def preus_anuals_font(df_anual_font, df_trim_font, geo, columnes, any_inici):
    """Preus anuals (total, segona mà i nou, en aquest ordre a `columnes`) de `geo` tal com els publica la font: la mitjana
    dels trimestres PONDERADA per les compravendes. És la mateixa xifra que ensenyen el mapa, les comparatives i les fitxes de
    demanda potencial; la mitjana simple dels trimestres en divergia (Manresa 2023: 1.141 en lloc de 1.099 €/m²). Només els
    anys que la font ja ha publicat sencers."""
    taula = tidy_Catalunya_anual(df_anual_font, ["Fecha"] + concatenate_lists(["prvivt_", "prvivs_", "prvivn_"], geo),
                                 any_inici, max_year, ["Any"] + columnes)
    taula = taula.apply(pd.to_numeric, errors="coerce").replace(0, np.nan)
    return _sense_cua_buida(_nomes_anys_publicats(taula, df_trim_font, "prvivt_"))


# Cada mitjana i el recompte que li fa de pes: compravendes per als preus i les superfícies, contractes per a les rendes de lloguer
# (el valor anual de la font és la mitjana dels trimestres ponderada així).
_PES_DEL_PREU = {"prvivt_": "trvivt_", "prvivs_": "trvivs_", "prvivn_": "trvivn_",
                 "supert_": "trvivt_", "supers_": "trvivs_", "supern_": "trvivn_", "pmvivalq_": "trvivalq_"}


def _mitjana_ponderada(valors, pesos):
    """Mitjana de `valors` (índex 'AAAATn') ponderada per `pesos` ({trimestre: compravendes}). Sense cap pes, mitjana simple."""
    valors = pd.to_numeric(valors, errors="coerce").dropna()
    if valors.empty:
        return np.nan
    w = np.array([pesos.get(str(t), 0.0) for t in valors.index], dtype=float)
    if w.sum() <= 0:
        return float(valors.mean())
    return float((valors.to_numpy(dtype=float) * w).sum() / w.sum())


def tidy_Catalunya(data_ori, columns_sel, fecha_ini, fecha_fin, columns_output):
    output_data = data_ori[["Trimestre"] + columns_sel][(data_ori["Fecha"]>=fecha_ini) & (data_ori["Fecha"]<=fecha_fin)]
    output_data.columns = ["Trimestre"] + columns_output

    taula = _sense_cua_buida(output_data.set_index("Trimestre").drop("Data", axis=1))
    # Les columnes de preu, superfície i renda porten el recompte de cada trimestre (a `attrs`): indicator_year() les fa servir per calcular
    # l'any en curs igual que la font calcula els anys tancats.
    pesos = {}
    for cru, nom in zip(columns_sel, columns_output):
        for preu, compravendes in _PES_DEL_PREU.items():
            col_pes = compravendes + str(cru)[len(preu):]
            if str(cru).startswith(preu) and col_pes in data_ori.columns:
                w = pd.to_numeric(data_ori[col_pes], errors="coerce").fillna(0).astype(float)
                pesos[nom] = dict(zip(data_ori["Trimestre"].astype(str), w))
    if pesos:
        taula.attrs["pesos_preu"] = pesos
    return taula

def tidy_Catalunya_anual(data_ori, columns_sel, fecha_ini, fecha_fin, columns_output):
    output_data = data_ori[columns_sel][(data_ori["Fecha"]>=fecha_ini) & (data_ori["Fecha"]<=fecha_fin)]
    output_data.columns = columns_output
    output_data["Any"] = output_data["Any"].astype(str)
    return(output_data.set_index("Any"))

def tidy_Catalunya_mensual(data_ori, columns_sel, fecha_ini, fecha_fin, columns_output):
    output_data = data_ori[["Fecha"] + columns_sel][(data_ori["Fecha"]>=fecha_ini) & (data_ori["Fecha"]<=fecha_fin)]
    output_data.columns = ["Fecha"] + columns_output
    output_data["Fecha"] = output_data["Fecha"].astype(str)
    return(_sense_cua_buida(output_data.set_index("Fecha")))

def tidy_present(data_ori, columns_sel, year, zero_es_dada=False, pesos=None, mateixos_trimestres=False):
    """Variacio acumulada de l'any en curs: mateixos trimestres als dos anys.

    `zero_es_dada` diu si un 0 d'aquesta columna es un valor o vol dir "sense
    dada". Ho decideix qui crida (indicator_year) amb la calibracio que ja fa
    servir per saber si l'indicador se suma o se'n fa la mitjana, aixi que no cal
    mantenir cap llista d'indicadors:

      - RECOMPTES (habitatges iniciats i acabats, compravendes, contractes de
        lloguer, qualificacions d'HPO): un trimestre amb 0 es un trimestre en que
        no se'n va fer cap. Descartar-lo deixava cada any amb un conjunt diferent
        de trimestres i la variacio comparava peres amb pomes. Mesurat sobre les
        dades: 1.024 columnes de flux donaven una variacio diferent de la
        correcta, i no per decimals -- els habitatges acabats de la Conca de
        Barbera passaven de 1+10 el 2025 a 3+0 el 2026 i la fitxa deia +200%
        quan la caiguda real es del 72,7%.
      - NIVELLS (preus, rendes, superficies, tipus): un 0 es impossible i vol dir
        que la font no ho ha publicat, aixi que se segueix descartant.

    Si l'any anterior suma 0, la variacio no existeix i es retorna NaN en lloc
    d'infinit: la targeta es queda sense variacio. Al reves (de N a 0) si que te
    sentit i surt -100%.

    Amb `mateixos_trimestres` (targetes de la web i de l'informe PDF) nomes es
    comparen els trimestres que tenen dada als dos anys: si a un municipi li falta
    el 1T del 2026, el 2T es compara amb el 2T del 2025 i no amb la mitjana del 1T
    i el 2T. Sense cap trimestre comu no hi ha variacio."""
    output_data = data_ori[["Trimestre"] + [columns_sel]].dropna()
    if not zero_es_dada:
        output_data = output_data[output_data[columns_sel] != 0]
    if mateixos_trimestres:
        any_dada, trimestre = output_data["Trimestre"].str[0:4], output_data["Trimestre"].str[-1]
        dos_anys = [str(year), str(int(year) - 1)]
        comuns = set(trimestre[any_dada == dos_anys[0]]) & set(trimestre[any_dada == dos_anys[1]])
        output_data = output_data[any_dada.isin(dos_anys) & trimestre.isin(comuns)]
    if output_data.empty:
        return np.nan
    output_data = output_data.copy()
    output_data["Trimestre_aux"] = output_data["Trimestre"].str[-1]
    output_data = output_data[(output_data["Trimestre_aux"]<=output_data['Trimestre_aux'].iloc[-1])]
    if pesos:   # preus: els mateixos trimestres de cada any, ponderats per les compravendes
        per_any = {a: _mitjana_ponderada(g.set_index("Trimestre")[columns_sel], pesos)
                   for a, g in output_data.groupby(output_data["Trimestre"].str[0:4])}
        actual, anterior = per_any.get(str(year), np.nan), per_any.get(str(int(year) - 1), np.nan)
        valor = (actual / anterior - 1) * 100 if anterior else np.nan
        return valor if np.isfinite(valor) else np.nan
    output_data["Any"] = output_data["Trimestre"].str[0:4]
    output_data = output_data.drop(["Trimestre", "Trimestre_aux"], axis=1)
    output_data = output_data.groupby("Any").mean().pct_change(fill_method=None).mul(100).reset_index()
    output_data = output_data[output_data["Any"]==str(year)]
    output_data = output_data.set_index("Any")
    if output_data.empty:
        return np.nan
    valor = output_data.values[0][0]
    return valor if np.isfinite(valor) else np.nan

def tidy_present_monthly(data_ori, columns_sel, year):
    # Filtre de mesos propi, igual que tidy_present_monthly_aux(): abans depenia
    # que qui la cridés li passés una taula ja retallada (tidy_Catalunya_m sí que
    # ho fa, tidy_Catalunya_mensual no). Amb una taula sense retallar comparava
    # els mesos publicats de l'any en curs contra els dotze de l'any anterior:
    # mesurat amb el consum de ciment, -48% en lloc de +10%. Per a qui ja
    # retallava, tornar-ho a fer no canvia res.
    output_data = data_ori[["Fecha"] + [columns_sel]].dropna(axis=0)
    if output_data.empty:
        return np.nan
    output_data["month_aux"] = output_data["Fecha"].dt.month
    output_data = output_data[(output_data["month_aux"]<=output_data['month_aux'].iloc[-1])]
    output_data = output_data.drop("month_aux", axis=1)
    output_data["Any"] = output_data["Fecha"].dt.year
    output_data = output_data.drop_duplicates(["Fecha", columns_sel])
    output_data = output_data.set_index("Fecha").groupby("Any").sum().pct_change(fill_method=None).mul(100).reset_index()
    output_data = output_data[output_data["Any"]==int(year)].set_index("Any")
    return(output_data.values[0][0]) if not output_data.empty else np.nan

def tidy_present_monthly_aux(data_ori, columns_sel, year):
    output_data = data_ori[["Fecha"] + columns_sel].dropna(axis=0)
    output_data["month_aux"] = output_data["Fecha"].dt.month
    output_data = output_data[(output_data["month_aux"]<=output_data['month_aux'].iloc[-1])]
    output_data["Any"] = output_data["Fecha"].dt.year
    output_data = output_data.drop_duplicates(["Fecha"] + columns_sel)
    output_data = output_data.set_index("Fecha").groupby("Any").sum().pct_change(fill_method=None).mul(100).reset_index()
    output_data = output_data[output_data["Any"]==int(year)].set_index("Any")
    return(output_data.values[0][0]) if not output_data.empty else np.nan

def tidy_diff_punt_a_punt(data_ori, columns_sel, year):
    """Diferència en punts bàsics entre l'ÚLTIM MES publicat de `year` i el mateix
    mes de l'any anterior. És la lectura que té sentit per a un tipus d'interès:
    on ha arribat el tipus, no la mitjana d'un any contra la mitjana de l'altre.

    Abans es feia amb mitjanes (tidy_present_monthly_diff per a l'any en curs i la
    diferència de mitjanes anuals per als tancats) i el número podia sortir amb el
    signe canviat: l'Euríbor a 3 mesos del 2026 donava -9,49 p.b. quan el juliol
    del 2026 estava 43,90 p.b. per damunt del juliol del 2025.

    Serveix igual per a un any tancat, on l'últim mes és el desembre: desembre
    contra desembre."""
    col = columns_sel[0] if isinstance(columns_sel, list) else columns_sel
    if "Fecha" not in getattr(data_ori, "columns", []) or col not in data_ori.columns:
        return np.nan
    serie = data_ori[["Fecha", col]].dropna()
    actual = serie[serie["Fecha"].dt.year == int(year)]
    if actual.empty:
        return np.nan
    mes = actual["Fecha"].iloc[-1].month
    anterior = serie[(serie["Fecha"].dt.year == int(year) - 1) & (serie["Fecha"].dt.month == mes)]
    if anterior.empty:
        return np.nan
    return (float(actual[col].iloc[-1]) - float(anterior[col].iloc[0])) * 100


def _frequencia_de_taula(taula, frequency_actual=None):
    """Quina freqüència li toca a `taula`: mensual si porta columna "Fecha" (les
    taules de tidy_Catalunya_m/_mensual), trimestral si l'índex és "Trimestre".
    Serveix perquè, en canviar de font, el càlcul també canviï de branca."""
    if "Fecha" in getattr(taula, "columns", []):
        return frequency_actual if frequency_actual in ("month", "month_aux") else "month"
    return None


def _subperiodes_any(data_ori, columns_sel, year, zero_es_dada=False):
    """Valors subanuals (trimestres o mesos) de `columns_sel` per a `year`, tant si
    l'índex és 'Trimestre' (YYYYTn, taules trimestrals via tidy_Catalunya) com si hi
    ha una columna 'Fecha' (taules mensuals via tidy_Catalunya_m).
    Per defecte es descarten els 0 a més dels NaN, perquè als NIVELLS (preus,
    rendes) un 0 vol dir "sense dada" i comptar-lo enfonsaria la mitjana. Als
    RECOMPTES, en canvi, un 0 és un valor, i qui crida ho indica amb
    `zero_es_dada`: sumar zeros no canvia la suma, però sí que canvia que la sèrie
    existeixi. Sense això, una comarca que no va iniciar cap habitatge
    plurifamiliar sortia com a "No disponible" en lloc de 0.

    El valor per defecte és False a propòsit: _operacio_any_obert() fa servir
    aquesta mateixa funció per calibrar, i allà el criteri no ha de canviar."""
    if columns_sel not in data_ori.columns:
        return pd.Series(dtype="float64")
    if "Fecha" in data_ori.columns:
        sub = data_ori[["Fecha", columns_sel]].dropna()
        sub = sub[sub["Fecha"].dt.year == int(year)]
    else:
        idx = data_ori.index.astype(str)
        sub = data_ori.loc[idx.str[:4] == str(year), [columns_sel]].dropna()
    if sub.empty:
        return pd.Series(dtype="float64")
    valors = pd.to_numeric(sub[columns_sel], errors="coerce").dropna()
    return valors if zero_es_dada else valors[valors != 0]


def _periodes_per_any(data_ori):
    """Quants subperíodes té un any sencer a `data_ori`: 4 si és trimestral (índex
    'AAAATn', via tidy_Catalunya) i 12 si és mensual (columna o índex de dates, via
    tidy_Catalunya_m / tidy_Catalunya_mensual)."""
    if "Fecha" in getattr(data_ori, "columns", []):
        return 12
    idx = pd.Index(data_ori.index.astype(str))
    return 4 if idx.str.match(r"^\d{4}T\d$").any() else 12


def _operacio_any_obert(df_annual, data_ori, columns_sel, anys_a_provar=8):
    """Diu si l'any encara obert s'ha de SUMAR o fer-ne la MITJANA.

    No hi ha cap llista d'indicadors escrita a mà (caldria mantenir-la cada cop que
    es canvia una etiqueta): es calibra amb els anys ja TANCATS, comparant el valor
    anual publicat amb dues hipòtesis, totes dues portades a l'escala d'un any:
      - NIVELL: l'any val la mitjana dels seus subperíodes;
      - FLUX:   l'any val aquesta mitjana multiplicada pels subperíodes que té un
                any sencer (4 si la taula és trimestral, 12 si és mensual).

    Comparar a escala d'any sencer és el que fa que funcioni encara que la taula
    estigui retallada, que és el cas habitual: tidy_Catalunya_m() only conserva els
    mesos fins a l'últim publicat, així que a la secció de Compravendes d'Espanya
    cada any hi arriba amb 6 mesos i no amb 12. Amb la comparació anterior, que
    exigia que la suma dels subperíodes quadrés amb l'anual, cap any no podia
    decidir i es queia a la reserva: les compravendes del 2026 sortien com 57.911
    (la mitjana mensual) en lloc de 347.464 (l'acumulat dels dos trimestres).

    Els anys amb un sol subperíode no compten: no distingeixen res. Si cap any no
    decideix, la calibració s'absté i el criteri passa a ser la NATURALESA de
    l'indicador (_zero_es_dada): els recomptes se sumen i els nivells es
    promedien. Abans, l'abstenció queia sempre a "mitjana", i això és el que feia
    que la Conca de Barberà ensenyés 0,5 habitatges acabats en lloc de 3: amb la
    font mensual, una comarca petita té dos o tres mesos amb dada i la resta a
    zero, la mitjana dels no-zero surt inflada i cap de les dues hipòtesis entra
    al marge. Mesurat sobre les 49 geografies: la calibració encerta 84 de 98 amb
    la taula mensual i 98 de 98 amb la trimestral; la regla per naturalesa, 98 de
    98. Només s'aplica quan la calibració no ha pogut decidir, així que no toca
    cap dels casos que sí decideix."""
    if df_annual is None or columns_sel not in getattr(df_annual, "columns", []):
        return "suma" if _zero_es_dada(columns_sel) else "mitjana"
    per_any = _periodes_per_any(data_ori)
    serie_anual = df_annual[columns_sel]
    if isinstance(serie_anual, pd.DataFrame):  # noms de columna duplicats
        serie_anual = serie_anual.iloc[:, 0]
    serie_anual = pd.to_numeric(serie_anual, errors="coerce").dropna()

    vots = {"suma": 0, "mitjana": 0}
    for any_, referencia in list(serie_anual.items())[-anys_a_provar:]:
        any_str = str(any_)[:4]
        if not any_str.isdigit():
            continue
        valors = _subperiodes_any(data_ori, columns_sel, any_str)
        if len(valors) < 2:
            continue
        mitjana = float(valors.mean())
        escala = max(abs(float(referencia)), 1e-9)
        # Les dues hipòtesis, totes dues portades a l'escala d'un any sencer.
        err_mitjana = abs(mitjana - float(referencia)) / escala
        err_suma = abs(mitjana * per_any - float(referencia)) / escala
        # El marge és ampli a propòsit: quan la taula ve retallada, els mesos que
        # hi queden no tenen per què ser representatius de l'any (estacionalitat).
        # Tot i així les dues hipòtesis es diferencien per un factor de 4 o 12, o
        # sigui que no es confonen: el que cal és que se'n descarti una de clara.
        if min(err_suma, err_mitjana) > 0.35:
            continue  # cap de les dues s'acosta: aquest any no decideix
        if abs(err_suma - err_mitjana) < 0.10:
            continue  # empat: tampoc no decideix
        vots["suma" if err_suma < err_mitjana else "mitjana"] += 1
    if vots["suma"] == vots["mitjana"]:  # cap any no decideix, o empat
        return "suma" if _zero_es_dada(columns_sel) else "mitjana"
    return "suma" if vots["suma"] > vots["mitjana"] else "mitjana"


def tidy_present_level(df_annual, data_ori, columns_sel, year):
    """Nivell en viu de `columns_sel` per a `year`, a partir dels trimestres/mesos
    d'aquell any que ja existeixen a `data_ori`. Complementa la taula anual
    (tidy_Catalunya_anual) quan l'any seleccionat encara és parcial i no hi surt.

    Abans sumava SEMPRE. Sumar és correcte per als indicadors de flux, però per als
    de nivell l'any val la MITJANA dels seus subperíodes, i sumar-los multiplicava
    el valor pel nombre de trimestres publicats: el 2026, el mercat laboral de
    Catalunya sortia exactament el doble (7.865 milers d'ocupats en lloc de 3.932) i
    els costos de construcció i l'Euríbor, el triple. L'operació la decideix ara
    _operacio_any_obert() indicador per indicador."""
    # Dues preguntes diferents, cadascuna amb la seva eina:
    #  - "un 0 d'aquesta columna és un valor?" -> _zero_es_dada(), per la naturalesa
    #    de l'indicador. Si no, un període amb 0 habitatges desapareixia i la
    #    targeta deia "No disponible" en lloc de 0.
    #  - "l'any obert se suma o se'n fa la mitjana?" -> _operacio_any_obert(), que
    #    ho calibra amb els anys tancats.
    valors = _subperiodes_any(data_ori, columns_sel, year, zero_es_dada=_zero_es_dada(columns_sel))
    if valors.empty:
        return np.nan
    pesos = data_ori.attrs.get("pesos_preu", {}).get(columns_sel)
    if pesos:
        return _mitjana_ponderada(valors, pesos)
    if _operacio_any_obert(df_annual, data_ori, columns_sel) == "suma":
        return float(valors.sum())
    return float(valors.mean())

# Sense @st.cache_data: es crida ~200 cops per rerun (un cop per mètrica) amb dos
# DataFrames com a arguments; fer-ne el hash costaria ~1 s per rerun mentre que el
# càlcul real són ~30 ms (mesurat: cachejar-la era ~30× més lent).
def indicator_year(df, df_aux, year, variable, tipus, frequency=None, df_aux_alt=None, decimals=None, per_cobertura=False):
    """`df_aux_alt` és la font de recanvi: si la principal no té cap dada de l'any
    demanat i la de recanvi sí, es fa servir aquesta. Amb `per_cobertura`, també
    quan la de recanvi cobreix més mesos de l'any que la principal.

    Les fonts han canviat de calendari. Fins al 2025 la producció de Catalunya
    arribava mes a mes, i les targetes de províncies i comarques la llegien
    d'allà; des del 2026 la Generalitat publica per trimestres i la sèrie mensual
    d'aquelles geografies es va quedar al desembre del 2025, o sigui que la
    targeta buscava el dato en una taula que ja no s'alimenta i es quedava en
    blanc mentre la taula trimestral de sota, a la mateixa pantalla, sí que
    tenia el 2026. A Espanya passa al revés: la mensual va per davant (arriba al
    febrer) i el trimestre encara no està sencer.

    Amb la font de recanvi no cal decidir-ho a mà ni saber quina va primer: es
    mira on hi ha dada d'aquell any i s'agafa. La freqüència s'ajusta sola a la
    taula que s'acaba fent servir, perquè cada forma de taula té el seu càlcul."""
    # S'arrodoneix un sol cop: la variació de les targetes agrupades, aquí (surt amb un decimal); la xifra, on es mostra
    # (98,5049 passava a 98,50 i sortia com a 98 en lloc de 99).
    if decimals is None:
        decimals = 6 if tipus == "level" else (1 if (tipus == "var" and _CAPTURA_TARGETES is not None) else 2)
    # `variable` arriba com a string a uns call sites i com a llista a
    # d'altres (herència del codi original: cada tidy_present_* espera un
    # format diferent). Normalitzem un cop aquí perquè la resta de la
    # funció no hagi de dependre de com l'ha passat qui crida.
    variable_str = variable[0] if isinstance(variable, list) else variable
    variable_list = variable if isinstance(variable, list) else [variable]
    # L'any demanat no surt a la taula anual (df): o bé és l'any en curs,
    # encara no tancat (per a aquest indicador concret), o bé un buit real
    # d'històric. Només tractem com "any obert" el primer cas — quan `year`
    # és l'any en curs o posterior a l'últim any tancat global — per no
    # confondre'l amb un forat genuí enmig de l'històric.
    any_tancat = year in df.index.astype(str).tolist()
    any_obert = (not any_tancat) and (int(year) >= LAST_CLOSED_YEAR)
    # El càlcul en viu (tidy_present i companyia) retalla TOTS els anys fins a
    # l'últim trimestre/mes publicat, de manera que compari peres amb peres: és
    # l'única manera honesta de calcular la variació d'un any que encara va a
    # mitges. Però per a un any ja TANCAT aquell retall sobra i distorsiona, i
    # abans s'aplicava igualment sempre que l'any triat fos LAST_CLOSED_YEAR.
    # El resultat era que la targeta ensenyava el nivell de l'any sencer al
    # costat d'una variació calculada només amb el primer trimestre, i
    # contradeia la taula anual que es pinta just a sota: a les rendes de
    # lloguer del 2025, -4,73% a la targeta contra +1,96% a la taula, amb el
    # signe canviat, perquè el 2024 va començar alt i baixar i el 2025 va
    # començar baix i pujar. Ara un any tancat agafa la variació acumulada a
    # tancament de la seva pròpia taula anual, i només l'any en curs fa servir
    # el càlcul en viu retallat.
    # Font de recanvi: només té sentit per a l'any obert, que és l'únic que es
    # calcula amb la taula subanual (un any tancat surt de la taula anual).
    if df_aux_alt is not None and any_obert:
        try:
            # Províncies i comarques (per_cobertura): el total (mensual) i el desglossament (trimestral) han de sumar els
            # mateixos mesos; amb la mensual al juny i la trimestral al setembre, els plurifamiliars superaven el total.
            if per_cobertura:
                canviar = len(_mesos_amb_dada(df_aux_alt, variable_str, year)) > len(_mesos_amb_dada(df_aux, variable_str, year))
            else:
                canviar = _subperiodes_any(df_aux, variable_str, year).empty and not _subperiodes_any(df_aux_alt, variable_str, year).empty
            if canviar:
                df_aux = df_aux_alt
                frequency = _frequencia_de_taula(df_aux, frequency)
        except Exception:
            pass
    usar_calcul_en_viu = any_obert
    # L'etiqueta de període només es desa a les targetes de la web (l'informe PDF hi passa per fora).
    if _PERIODES_TARGETA is not None and any_obert:
        comparable = tipus == "var" and df_aux.index.name == "Trimestre" and frequency not in ("month", "month_aux")
        periode = _periode_dades(df_aux, variable_str, year, un_sol_mes=(tipus == "diff"), comparable=comparable)
        _PERIODES_TARGETA["xifra" if tipus == "level" else "variacio"] = periode
    # Els "diff" són només les quatre targetes de tipus d'interès d'Espanya, i van
    # totes per la comparació punt a punt, tant si l'any és obert com tancat: el
    # que interessa d'un tipus és on ha arribat, no la mitjana de l'any. Amb un any
    # tancat, l'últim mes és el desembre, o sigui desembre contra desembre.
    if tipus == "diff" and frequency in ("month", "month_aux"):
        return(round(tidy_diff_punt_a_punt(df_aux, variable_list, year),decimals))
    if (usar_calcul_en_viu and (frequency=="month") and (tipus=="var")):
        return(round(tidy_present_monthly(df_aux, variable_str, year),decimals))
    if (usar_calcul_en_viu and (frequency=="month_aux") and (tipus=="var")):
        return(round(tidy_present_monthly_aux(df_aux, variable_list, year),decimals))
    if tipus == "diff" and usar_calcul_en_viu and df_aux.index.name == "Trimestre":
        return np.nan   # els punts bàsics no es poden treure de la taula trimestral
    if (usar_calcul_en_viu and ((tipus=="var") or (tipus=="diff")) and (df_aux.index.name == "Trimestre")):
        # tidy_present espera una taula trimestral (índex "Trimestre"). Si
        # frequency no s'ha indicat però df_aux és en realitat mensual
        # (índex "Fecha", com passa en algun call site que mai havia arribat
        # a executar aquesta branca fins ara), no ho intentem: es deixa
        # "nan" en comptes de barrejar estructures incompatibles.
        try:
            # Un 0 és una dada als recomptes i un "sense dada" als nivells, igual que
            # a les taules i al mapa: mateix criteri a tota l'app.
            return(round(tidy_present(df_aux.reset_index(), variable_str, year, zero_es_dada=_zero_es_dada(variable_str),
                                      pesos=df_aux.attrs.get("pesos_preu", {}).get(variable_str),
                                      mateixos_trimestres=tipus == "var"),decimals))
        except Exception:
            return np.nan
    if tipus=="level":
        df_level = df[df.index==year][variable_str]
        if not df_level.empty:
            return round(df_level.values[0],decimals)
        if any_obert:
            # Any en curs sense fila a la taula anual (encara no tancat): càlcul en
            # viu amb els trimestres/mesos ja disponibles. Es passa `df` (la taula
            # anual) perquè tidy_present_level pugui deduir, amb els anys ja
            # tancats, si aquest indicador s'ha de sumar o fer-ne la mitjana.
            valor = tidy_present_level(df, df_aux, variable_str, year)
            return round(valor,decimals) if pd.notna(valor) else np.nan
        return np.nan
    if tipus=="var":
        # fill_method=None a totes les crides a pct_change() de l'app: per defecte
        # pandas omple els NaN amb el valor anterior ABANS de calcular, o sigui que
        # un forat a la sèrie feia que la variació es calculés contra una dada que
        # no era la de l'any anterior. Passa a 548 columnes municipals (sobretot
        # rendes de lloguer de pobles petits, que van a salts), 75 de territorials
        # i 25 de districte: si un poble té renda el 2020, res el 2021 i el 2022, i
        # dada el 2023, la variació del 2023 sortia calculada contra la del 2020
        # com si fos l'any anterior. Ara surt NaN, que és el que toca: no és
        # comparable. A més, pandas ja avisa que canviarà aquest comportament per
        # defecte, i així l'app no canviarà de resultat sola en una actualització.
        df = df[variable_str].pct_change(fill_method=None).mul(100)
        df = df[df.index==year]
        return(round(df.values[0],decimals)) if not df.empty else np.nan
    if tipus=="diff":
        df = df[variable_str].diff().mul(100)
        df = df[df.index==year]
        return(round(df.values[0],decimals)) if not df.empty else np.nan

# ========== GESTIÓ TEMPORAL AUTOMÀTICA ==========
# Cada indicador detecta el seu propi darrer període disponible a partir de
# les dades reals de la seva font (DT_monthly/DT_terr/DT_terr_y i equivalents
# de municipi/districte), en comptes de dependre de datetime.now() o d'un
# únic any/trimestre global. Sense @st.cache_data pel mateix motiu que
# indicator_year: operen sobre columnes ja carregades, el cost real és
# ínfim comparat amb el cost de fer-ne el hash.
def _familia_de_columna(col):
    """La família d'un indicador: el nom sense la geografia final. De
    "prvivt_Cervelló" en surt "prvivt_", que és la família de TOTS els municipis;
    de "iniviv_uni_50m2_Manresa", "iniviv_uni_50m2_". Les columnes sense
    geografia (trvivnes, ipves) es queden com estan i llavors la família és la
    pròpia columna."""
    return col.rsplit("_", 1)[0] + "_" if "_" in col else col


def _periodes_publicats(col, df, year, date_col="Fecha"):
    """Quants períodes (trimestres o mesos, segons `df`) de `year` té publicats la
    FAMÍLIA d'indicador de `col`, mirant totes les geografies alhora."""
    familia = _familia_de_columna(col)
    cols = [c for c in df.columns if c.startswith(familia)] or [col]
    te_dada = df[cols].notna().any(axis=1)
    return int((te_dada & (pd.to_datetime(df[date_col]).dt.year == year)).sum())


def last_closed_year(col, df_annual, df_quarterly=None, df_monthly=None, date_col="Fecha"):
    """Darrer any TANCAT per a `col`: aquell del qual la FONT ja ha publicat tots
    els períodes (4 trimestres o 12 mesos).

    Es mira a la FAMÍLIA d'indicador -- totes les geografies alhora -- i no a la
    columna concreta, perquè són dues coses diferents: que la font encara no hagi
    tret el trimestre, i que aquell municipi no tingui prou transaccions perquè
    se'n publiqui el valor. Amb la comprovació per columna, cinc municipis petits
    perdien l'any 2025 sencer tot i que la font sí que en tenia el valor anual:
    a Cervelló el preu del 2025 (2.088 €/m²) no sortia ni a la taula, ni a
    l'Excel, ni al PDF, perquè d'aquell municipi només se n'havia publicat un
    trimestre. Alcover, Bescanó, Cassà de la Selva i Celrà, igual.

    És el mateix criteri que ja fa servir _nomes_anys_publicats() per a les
    taules anuals de preus. Si `col` no és a cap font de més freqüència (p. ex.
    les qualificacions d'HPO), es confia en el darrer any no nul de df_annual.
    None si `col` no té cap dada anual."""
    if col not in df_annual.columns:
        return None
    years = sorted(df_annual.loc[df_annual[col].notna(), date_col].astype(int).unique(), reverse=True)

    for year in years:
        if df_quarterly is not None and col in df_quarterly.columns:
            if _periodes_publicats(col, df_quarterly, year, date_col) >= 4:
                return year
            continue
        if df_monthly is not None and col in df_monthly.columns:
            if _periodes_publicats(col, df_monthly, year, date_col) >= 12:
                return year
            continue
        return year
    return None


def annual_upper_bound(col, df_annual=None, df_quarterly=None, df_monthly=None, default=None):
    """Límit superior per a les taules anuals (tidy_Catalunya_anual): l'últim
    any tancat per a `col` (last_closed_year), en comptes del CURRENT_YEAR_LIMIT
    fix. Evita que un any en curs (parcial) aparegui a les taules 'DADES
    ANUALS' com si fos un any complet. Per defecte usa les taules d'Espanya/
    Catalunya (DT_terr_y/DT_terr/DT_monthly); per a municipi/districte,
    passar df_annual=DT_mun_y (o DT_dis_y) i df_quarterly=DT_mun (o DT_dis)."""
    df_annual = df_annual if df_annual is not None else DT_terr_y
    df_quarterly = df_quarterly if df_quarterly is not None else DT_terr
    df_monthly = df_monthly if df_monthly is not None else DT_monthly
    year = last_closed_year(col, df_annual, df_quarterly=df_quarterly, df_monthly=df_monthly)
    return year if year is not None else (default if default is not None else max_year)


def last_available_year(col, df_quarterly=None, df_monthly=None, df_annual=None):
    """Últim any amb ALGUNA dada real (no cal que estigui tancat) per a `col`,
    consultant primer la font trimestral, després la mensual, després
    l'anual (la primera que tingui la columna amb dades). A diferència de
    last_closed_year (que exigeix l'any complet, 4 trimestres/12 mesos),
    aquesta detecta el moment en què comença a haver-hi dada real d'un any
    nou — necessari perquè Espanya/Catalunya solen tenir dada uns mesos
    abans que comarques/municipis/districtes per al mateix indicador."""
    anys = []
    for df, date_col in ((df_quarterly, "Fecha"), (df_monthly, "Fecha"), (df_annual, "Fecha")):
        if df is None or col not in df.columns:
            continue
        valid = df.loc[df[col].notna(), date_col]
        if valid.empty:
            continue
        val = valid.iloc[-1]
        anys.append(int(val) if isinstance(val, (int, np.integer)) else int(pd.to_datetime(val).year))
    # El MÉS RECENT de totes les fonts, no el de la primera que tingui la columna:
    # des del 2026 unes geografies van per davant en trimestral i d'altres en
    # mensual, i amb la primera font el desplegable amagava un any que sí que
    # existia a l'altra (Espanya/Producció es quedava al 2025 tot i tenir gener i
    # febrer del 2026 a la mensual).
    return max(anys) if anys else None


def _any_amb_prou_periodes(col, year, df_quarterly=None, df_monthly=None):
    """True si la font de `col` ja ha publicat prou períodes de `year` perquè sigui
    l'any per defecte del desplegable: 2 trimestres o 6 mesos. Es compta per família
    d'indicador, com a last_closed_year: que un poble petit no tingui valor en un
    trimestre no ha de canviar-li l'any amb què s'obre la pantalla."""
    if df_quarterly is not None and col in df_quarterly.columns and _periodes_publicats(col, df_quarterly, year) >= MIN_TRIMESTRES_ANY_PER_DEFECTE:
        return True
    return df_monthly is not None and col in df_monthly.columns and _periodes_publicats(col, df_monthly, year) >= MIN_MESOS_ANY_PER_DEFECTE


def year_selector_options(ref_col, df_quarterly=None, df_monthly=None, df_annual=None, start_year=2018, nomes_tancats=False):
    """(available_years, index_year) per al desplegable "Selecciona un any"
    d'una pestanya concreta: available_years arriba fins a l'últim any amb
    ALGUNA dada real de `ref_col` (l'indicador propi d'aquella geografia,
    p. ex. iniviv_Barcelona per a Municipis=Barcelona), encara que sigui
    parcial. La selecció per defecte (index_year) és l'any en curs quan la
    font ja n'ha publicat prou períodes (_any_amb_prou_periodes) i, si no,
    l'últim any TANCAT: així, a principis d'any la pàgina no s'obre amb un
    any gairebé buit.

    Un any en curs mostra les xifres acumulades dels períodes publicats fins
    ara, i les variacions es comparen amb el mateix període de l'any anterior
    (indicator_year). A propòsit, la pantalla no ho avisa amb cap text: el
    títol només diu "ANY 2026".

    Amb nomes_tancats=True només s'ofereixen anys tancats. És el cas del mapa
    interactiu: pinta totals absoluts, i els de mig any no es poden comparar
    amb els d'un any sencer."""
    if nomes_tancats:
        return list(range(start_year, LAST_CLOSED_YEAR + 1)), LAST_CLOSED_YEAR
    last_real_year = last_available_year(ref_col, df_quarterly=df_quarterly, df_monthly=df_monthly, df_annual=df_annual)
    upper = max(last_real_year, LAST_CLOSED_YEAR) if last_real_year is not None else LAST_CLOSED_YEAR
    years = list(range(start_year, upper + 1))
    default = LAST_CLOSED_YEAR if LAST_CLOSED_YEAR in years else years[-1]
    for year in range(upper, LAST_CLOSED_YEAR, -1):
        if _any_amb_prou_periodes(ref_col, year, df_quarterly=df_quarterly, df_monthly=df_monthly):
            default = year
            break
    return years, default


@st.cache_data(show_spinner=False)
def concatenate_lists(list1, list2):
    result_list = []
    for i in list1:
        result_element = i+ list2
        result_list.append(result_element)
    return(result_list)


def _informe_conjuntura_actual():
    """El PDF de l'informe de conjuntura que s'ofereix per descarregar: el de data d'edició més
    recent de CARPETA_INFORME_CONJUNTURA (normalment només n'hi ha un). La data és la primera
    "dd.mm.aa" del nom, que és la de la ponència: "Ponència general 02.10.26 (gen 29.09.26
    16.13).pdf" és del 2/10/2026 i no del 29/9 en què es va generar. Si el nom no en porta, la de
    modificació del fitxer. Retorna (ruta, data, mtime_ns, mida) o None si no n'hi ha cap."""
    carpeta = Path(CARPETA_INFORME_CONJUNTURA)
    if not carpeta.is_dir():
        return None
    candidats = []
    for ruta in carpeta.iterdir():
        if ruta.suffix.lower() != ".pdf" or not ruta.is_file():
            continue
        info = ruta.stat()
        data = None
        m = re.search(r"(\d{2})\.(\d{2})\.(\d{2})", ruta.name)
        if m:
            try:
                data = datetime(2000 + int(m.group(3)), int(m.group(2)), int(m.group(1))).date()
            except ValueError:
                data = None
        if data is None:
            data = datetime.fromtimestamp(info.st_mtime).date()
        candidats.append((data, info.st_mtime_ns, str(ruta), info.st_size))
    if not candidats:
        return None
    data, mtime_ns, ruta, mida = max(candidats)
    return ruta, data, mtime_ns, mida


def _url_pdf_obert(ruta, clau):
    """URL perquè un PDF de la carpeta del projecte s'obri en una pestanya nova des d'un enllaç.

    El servidor d'estàtics de Streamlit només serveix imatges (qualsevol altre fitxer surt com a
    text) i st.download_button força la descàrrega. El gestor de fitxers de mitjans, en canvi,
    serveix el PDF amb el seu tipus ("application/pdf") i sense forçar descàrrega, així que el
    navegador l'obre. És API interna de Streamlit (requirements fixa la 1.37.1): si falla, retorna
    None i la targeta surt sense enllaç. Es torna a registrar a cada execució, perquè Streamlit
    esborra els fitxers que una sessió ha deixat de fer servir."""
    try:
        from streamlit.runtime import Runtime
        return Runtime.instance().media_file_mgr.add(str(ruta), "application/pdf", clau)
    except Exception:
        return None


# Fitxes de demanda potencial d'habitatge (versió remasteritzada): una pàgina HTML autocontinguda
# per municipi (sense scripts ni recursos externs), copiada tal com surt del procés de l'estudi
# a Resources/fitxes_demanda/<codi INE>.html. Per refrescar-les n'hi ha prou de tornar a copiar-les.
FITXES_DEMANDA_DIR = Path(__file__).resolve().parent / "Resources" / "fitxes_demanda"


@st.cache_data(show_spinner=False)
def carrega_fitxa_demanda(municipi):
    """HTML de la fitxa de demanda potencial del municipi (nom del maestre), o None si no en té.
    Es busca pel codi INE del maestre, no pel nom."""
    try:
        codi = pd.to_numeric(maestro_mun.loc[maestro_mun["Municipi"] == municipi, "Codi"], errors="coerce").dropna()
        if codi.empty:
            return None
        ruta = FITXES_DEMANDA_DIR / f"{int(codi.iloc[0])}.html"
        return ruta.read_text(encoding="utf-8") if ruta.exists() else None
    except Exception:
        return None


# Colors de la fitxa en origen (paleta turquesa de l'informe) -> paleta de la web, per mode.
# Es canvien en carregar-la: els fitxers de Resources/fitxes_demanda es queden tal com surten
# de l'estudi. Intensitat alta = el color de marca, mitjana = l'accent, moderada = el tint clar.
_FITXA_DEMANDA_PALETES = {
    "light": {
        "alta": "#C1571E", "mitjana": "#E3A94C", "moderada": "#F3DEC4", "text_fosc": "#34231A",
        "pagina": "#FDF9F2", "targeta": "#FFFFFF", "text": "#34231A", "text_suau": "#6B5547",
        "linia": "rgba(193,87,30,.22)", "linia_suau": "rgba(193,87,30,.12)", "ombra": "rgba(0,0,0,.08)",
        "anell": "rgba(193,87,30,.45)", "text_alta": "#FFFFFF",
    },
    "dark": {
        "alta": "#E0975A", "mitjana": "#A8672F", "moderada": "#4A3322", "text_fosc": "#F2E6D8",
        "pagina": "#17130F", "targeta": "#251D16", "text": "#F2E6D8", "text_suau": "#C9B7A4",
        "linia": "rgba(224,151,90,.34)", "linia_suau": "rgba(224,151,90,.16)", "ombra": "rgba(0,0,0,.45)",
        "anell": "rgba(224,151,90,.55)", "text_alta": "#1A120B",
    },
}


def adapta_fitxa_demanda(html, dark=False):
    """La fitxa amb els colors i el fons de la web (clar o fosc) en lloc de la paleta turquesa i el
    fons gris de l'informe. Canvia els colors i afegeix un full d'estil al final; no toca el text."""
    p = _FITXA_DEMANDA_PALETES["dark" if dark else "light"]
    # Nom de la font de l'oferta: a la web és l'Estudi d'Oferta d'obra nova de l'APCE, no "Atlas"
    # ("L'oferta d'obra nova (Atlas) hi consta per a…" i "(Atlas, període més recent)").
    html = html.replace("(Atlas", "(Estudi d'Oferta d'obra nova APCE")
    # Peu de la fitxa ("…rèplica de la metodologia de l'informe APCE/Diputació de Barcelona (2014)"):
    # a la web no hi va.
    html = re.sub(r'<div class="peu">.*?</div>\s*', "", html, flags=re.S)
    # Caselles de resum: fons i color del text van junts a l'estil en línia.
    html = html.replace("background:#226A70; color:#FFFFFF;", f"background:{p['alta']}; color:{p['text_alta']};")
    html = html.replace("background:#65C8D0; color:#0B3A3E;", f"background:{p['mitjana']}; color:{p['text_fosc'] if not dark else '#FFFFFF'};")
    html = html.replace("background:#A8DDE2; color:#0B3A3E;", f"background:{p['moderada']}; color:{p['text_fosc']};")
    # Cercles de semàfor, marca "(−)" i la resta de menys-usos del mateix color.
    for orig, nou in (("#226A70", p["alta"]), ("#65C8D0", p["mitjana"]), ("#A8DDE2", p["moderada"]),
                      ("#435254", p["text_suau"]), ("#5C6E71", p["text_suau"]), ("#616161", p["text_suau"]),
                      ("rgba(34,106,112,.45)", p["anell"])):
        html = html.replace(orig, nou)
    css = (
        "<style>"
        f"html{{color-scheme:{'dark' if dark else 'light'};}}"
        f"body{{background:{p['pagina']} !important;color:{p['text']} !important;padding:0 !important;"
        "font-family:'Source Sans Pro','Segoe UI',Arial,sans-serif !important;}"
        f".contenidor{{background:{p['targeta']} !important;box-shadow:0 1px 4px {p['ombra']} !important;"
        f"border:1px solid {p['linia']};}}"
        f"h1,h2{{color:{p['text']} !important;}}"
        f"h2{{border-bottom:2px solid {p['linia']} !important;}}"
        f"td{{border-bottom:1px solid {p['linia_suau']} !important;}}"
        f"td.etiqueta{{color:{p['text']} !important;}}"
        f".subtitol,.peu,td.sense-dada,tr.capcalera-comparativa td.valor{{color:{p['text_suau']} !important;}}"
        f"tr.subapartat td{{color:{p['text_suau']} !important;border-bottom:1px solid {p['linia']} !important;}}"
        f"tr.capcalera-comparativa td.valor{{border-bottom:2px solid {p['linia']} !important;}}"
        f".cercle-semafor{{box-shadow:inset 0 0 0 1px {p['anell']} !important;}}"
        "</style>"
    )
    return html + css


def mostra_intro_fitxa_demanda():
    """Context de la fitxa, abans d'ella: què mesura l'índex i quins municipis inclou. Text de la
    presentació (apartats 1.1 i 1.2) de l'informe d'indicadors de demanda potencial d'habitatge."""
    st.markdown(
        """
<div class="intro-fitxa-demanda">
<h4>Què mesura l'índex de demanda potencial d'habitatge</h4>
<p>L'índex resumeix en una sola xifra la informació de 16 indicadors de cada municipi i respon a una
pregunta concreta: <strong>on es donen avui més condicions perquè la demanda d'habitatge es materialitzi i,
per tant, perquè la demanda absorbeixi l'habitatge nou que s'hi promogui?</strong> Per això mesura posicions
relatives: un valor positiu situa el municipi per sobre de la mitjana dels 212 analitzats i un de negatiu,
per sota. Els municipis es classifiquen en tres nivells d'intensitat de demanda potencial: alta o moderada,
quan queden a 0,25 punts de l'índex o més per sobre o per sota de la mitjana, i mitjana, en la resta.</p>
<p>Aquests nivells expressen una posició relativa de com és de propícia la promoció en aquell municipi i no
una mesura quantificable de la necessitat d'habitatge, que és present en tots els municipis analitzats
després de diversos anys amb una producció per sota de les necessitats. Una intensitat moderada, per tant,
no vol dir que hi sobri habitatge, sinó que, comparativament, hi concorren menys factors que en facilitin
l'absorció. Finalment, en ser una mesura relativa, serveix per comparar municipis en un moment concret, però
no per seguir-ne l'evolució.</p>
<p>L'anàlisi inclou els <strong>212 municipis de més de 5.000 habitants</strong> d'un total de 947 municipis de
Catalunya: representen el 22% dels municipis, però hi viu el 90% de la població.</p>
</div>
""",
        unsafe_allow_html=True,
    )


def mostra_fitxa_demanda(html):
    """Mostra la fitxa en un iframe que s'ajusta sol a l'alçada del contingut (les fitxes no en
    porten script; l'ajust l'afegeix aquest embolcall). Si el navegador no deixa accedir a
    l'iframe, queda l'alçada fixa amb desplaçament."""
    html = adapta_fitxa_demanda(html, dark=st.session_state.get("theme") == "dark")
    # Es mesura el cos de la fitxa i no el document: el scrollHeight del document no baixa mai de
    # l'alçada del marc, així que, un cop el marc era més alt que la fitxa, cada ajust (+2 px)
    # tornava a disparar el resize i el marc creixia sense parar (de 8.247 a 8.493 px en dos
    # segons al mòbil). L'alçada del cos només depèn del contingut i de l'amplada.
    ajust = (
        "<script>(function(){try{var f=window.frameElement;if(!f)return;var b=document.body;"
        "function h(){var s=getComputedStyle(b);var a=Math.ceil(b.getBoundingClientRect().height"
        "+parseFloat(s.marginTop||0)+parseFloat(s.marginBottom||0))+2;"
        "if(Math.abs(f.getBoundingClientRect().height-a)>1)f.style.height=a+'px';}"
        "h();window.addEventListener('load',h);window.addEventListener('resize',h);"
        "new ResizeObserver(h).observe(b);}catch(e){}})();</script>"
    )
    components.html(html + ajust, height=2200, scrolling=True)


@st.cache_data(show_spinner=False)
def _targeta_miniatura(url, img, text, alt):
    """Targeta d'un document (informe sectorial, nota de conjuntura): la miniatura de la
    portada com a enllaç que obre el PDF en una pestanya nova. Sense `url` (encara no
    publicat) la targeta surt igual però sense enllaç."""
    interior = (
        f'<img src="data:image/jpeg;base64,{_img_to_data_uri(img)}" alt="{alt}" class="informe-sectorial-img">'
        f'<span class="informe-sectorial-caption">{text}</span>'
    )
    if not url:
        return f'<div class="informe-sectorial-link">{interior}</div>'
    return f'<a href="{url}" target="_blank" rel="noopener noreferrer" class="informe-sectorial-link">{interior}</a>'


@st.cache_data(show_spinner=False)
def _img_to_data_uri(path):
    """Llegeix una imatge local i la retorna com a base64, per incrustar-la en HTML (p.ex. una
    imatge dins d'un enllaç <a>, cosa que st.image() no permet fer directament)."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _escriu_full_excel(writer, df, sheet_name, number_format="#,##0", files_un_decimal=()):
    """Escriu una taula com a full d'Excel amb el format de l'app (capçalera terracota, files en zebra, números amb format,
    columnes ajustades i capçalera fixada). Compartit pel botó d'una taula i per l'Excel únic de la pantalla."""
    from openpyxl.styles import Font, PatternFill, Alignment, Border
    from openpyxl.utils import get_column_letter

    # Taules que a pantalla porten decimals: a l'Excel, les files amb valors no enters en mostren dos (el valor desat és el de la font).
    amb_decimals = bool(df.attrs.get("excel_decimals"))
    # Es converteix a numèric perquè Excel ho tracti com a números i s'hi puguin aplicar fórmules directament.
    df = df.copy().apply(_try_num_col)
    # table_trim() retorna columnes en MultiIndex (Any, Trimestre): 2 files de
    # capçalera en lloc d'1. Es detecta per estilitzar-les/fixar-les totes.
    header_rows = getattr(df.columns, "nlevels", 1)

    BRAND_FILL = PatternFill(start_color="C1571E", end_color="C1571E", fill_type="solid")
    BRAND_FONT = Font(color="FFFFFF", bold=True)
    ZEBRA_FILL = PatternFill(start_color="E3A94C", end_color="E3A94C", fill_type="solid")
    WHITE_FILL = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
    CENTER = Alignment(horizontal="center", vertical="center")
    NO_BORDER = Border()

    df.to_excel(writer, sheet_name=sheet_name, index=True, header=True)
    ws = writer.sheets[sheet_name]
    # pandas afegeix una fila buida just després d'una capçalera de columnes
    # MultiIndex (Any/Trimestre a table_trim): es descarta si és realment buida.
    if header_rows > 1 and all(ws.cell(header_rows + 1, c).value is None for c in range(1, ws.max_column + 1)):
        ws.delete_rows(header_rows + 1, 1)
    data_start = header_rows + 1
    for row in ws.iter_rows(min_row=1, max_row=header_rows):
        for cell in row:
            cell.fill = BRAND_FILL
            cell.font = BRAND_FONT
    # Noms dels indicadors (columna A, sota la capçalera): mateix estil que la 1a/2a fila.
    for row in ws.iter_rows(min_row=data_start, max_row=ws.max_row, min_col=1, max_col=1):
        for cell in row:
            cell.fill = BRAND_FILL
            cell.font = BRAND_FONT
    for row_idx in range(data_start, ws.max_row + 1):
        # files_un_decimal: files (per nom, columna A) que porten un decimal en una taula
        # on la resta són recomptes, p. ex. els "% X" de les compravendes per adquirent.
        format_fila = "#,##0.0" if ws.cell(row_idx, 1).value in files_un_decimal else number_format
        if amb_decimals and format_fila == "#,##0":
            valors = [ws.cell(row_idx, c).value for c in range(2, ws.max_column + 1)]
            if any(isinstance(v, float) and v == v and not v.is_integer() for v in valors):
                format_fila = "#,##0.00"
        for col_idx in range(2, ws.max_column + 1):
            cell = ws.cell(row_idx, col_idx)
            if isinstance(cell.value, (int, float)):
                cell.number_format = format_fila
            cell.fill = ZEBRA_FILL if (row_idx - data_start) % 2 == 1 else WHITE_FILL
    # Sense vores enlloc (evita els divisors negres per defecte d'algunes graelles).
    for row in ws.iter_rows(min_row=1, max_row=ws.max_row):
        for cell in row:
            cell.alignment = CENTER
            cell.border = NO_BORDER
    # Columnes fusionades (capçalera "Any" a table_trim) trenquen col_cells[0].column_letter
    # perquè les MergedCell no tenen aquest atribut: cal l'índex de columna explícit.
    for col_idx in range(1, ws.max_column + 1):
        letter = get_column_letter(col_idx)
        max_len = max((len(str(ws.cell(r, col_idx).value)) for r in range(1, ws.max_row + 1) if ws.cell(r, col_idx).value is not None), default=8)
        ws.column_dimensions[letter].width = min(max(max_len + 2, 10), 40)
    ws.freeze_panes = f"B{data_start}"


@st.cache_data(show_spinner=False, max_entries=500)
def _build_download_href(df, filename, number_format="#,##0", files_un_decimal=()):
    # Part cara (to_excel + base64, ~46 ms): es cacheja segons el contingut del
    # DataFrame i el nom del fitxer, per no regenerar l'Excel a cada rerun quan
    # les dades no han canviat.
    sheet_name = re.sub(r'[\\/*?:\[\]]', "_", filename.rsplit(".", 1)[0])[:31] or "Dades"
    towrite = io.BytesIO()
    with pd.ExcelWriter(towrite, engine="openpyxl") as writer:
        _escriu_full_excel(writer, df, sheet_name, number_format, files_un_decimal)
    towrite.seek(0)
    b64 = base64.b64encode(towrite.read()).decode("latin-1")
    return f"""<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="{filename}">
    <button class="download-button">Descarregar</button></a>"""


# Abreviatures dels noms d'indicador perquè el full càpiga als 31 caràcters que permet Excel sense perdre el que els distingeix.
_ABREVIATURES_FULL = (
    ("Qualificacions provisionals d'HPO", "HPO provisionals"), ("Qualificacions definitives d'HPO", "HPO definitives"),
    ("Índex de Preus al Consum (IPC)", "IPC"), ("Superfície mitjana d'habitatge de ", "Superfície "),
    ("Superfície mitjana ", "Superfície "), ("d'habitatge de ", ""), ("d'habitatge ", ""), ("habitatge ", ""),
)


def _nom_full_excel(filename, usats, df=None, territori=""):
    """Nom llegible del full d'Excel d'una taula, a partir del nom del fitxer que li donaria el botó d'una taula
    ("Compravendes_Abrera_anual.xlsx" -> "Anual · Compravendes"). Sense el territori (ja és al nom del fitxer i a la pantalla),
    abreujat, de 31 caràcters com a màxim (límit d'Excel) i sense repetits: si dues taules s'haguessin de dir igual, la segona
    es diu pel seu primer indicador, i si tampoc no basta, porta un número. Retorna (nom del full, descripció completa)."""
    norm = lambda t: re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode().lower())
    base = filename.rsplit(".", 1)[0]
    if base.endswith("_variacio_anual"):
        periode, curt, base = "Variació anual", "Var. anual", re.sub(r"_variacio_anual$", "", base)
    elif base.endswith("_anual") or base.startswith("Demografia_"):
        periode, curt, base = "Anual", "Anual", re.sub(r"_anual$", "", base)
    elif re.search(r"_(19|20)\d{2}$", base):
        periode, curt, base = "Mensual", "Mensual", re.sub(r"_(19|20)\d{2}$", "", base)
    else:
        periode, curt = "Trimestral", "Trim."
    base = re.sub(r"^Comparativa_", "", base)
    base = re.sub(r"_(municipis|comarques|districtes|provincies|ambits)$", "", base)
    trossos = base.split("_")
    if len(trossos) > 1 and norm(trossos[-1]) in {norm(territori), "espanya", "catalunya"}:
        trossos = trossos[:-1]
    tema = " ".join(trossos)
    complet = f"{periode} · {tema}"
    curt_tema = tema
    for llarg, abrev in _ABREVIATURES_FULL:
        curt_tema = curt_tema.replace(llarg, abrev)
    neteja = lambda t: re.sub(r'[\\/*?:\[\]]', "", t)
    nom = neteja(f"{curt} · {' '.join(curt_tema.split())}")[:31]
    if nom in usats and df is not None and len(df.index):
        nom = neteja(f"{curt} · {' '.join(str(df.index[0]).split())}")[:31]
    final, n = nom, 2
    while final in usats:
        sufix = f" ({n})"
        final, n = nom[:31 - len(sufix)] + sufix, n + 1
    return final, complet


@st.cache_data(show_spinner=False, max_entries=64)
def _build_excel_pantalla(taules, nom_fitxer, territori=""):
    """Un únic Excel amb una taula per full (i, si n'hi ha més de 4, un full «Índex» al davant que diu què hi ha a cada full).
    `taules`: tupla de (nom de fitxer de la taula, DataFrame, format numèric, files amb un decimal). Retorna el botó (un enllaç
    amb les dades incrustades, com el de cada taula, perquè descarregar no recarregui la pàgina)."""
    from openpyxl.styles import Font, PatternFill
    usats, fulls = set(), []
    for filename, df, number_format, files_un_decimal in taules:
        nom, complet = _nom_full_excel(filename, usats, df, territori)
        usats.add(nom)
        fulls.append((nom, complet, df, number_format, files_un_decimal))
    towrite = io.BytesIO()
    with pd.ExcelWriter(towrite, engine="openpyxl") as writer:
        if len(fulls) > 4:
            index = pd.DataFrame({
                "Full": [f[0] for f in fulls],
                "Taula": [f[1] for f in fulls],
                "Indicadors": [", ".join(str(x) for x in list(f[2].index[:3])) + ("…" if len(f[2].index) > 3 else "") for f in fulls],
            })
            index.to_excel(writer, sheet_name="Índex", index=False)
            ws = writer.sheets["Índex"]
            for cell in ws[1]:
                cell.fill = PatternFill(start_color="C1571E", end_color="C1571E", fill_type="solid")
                cell.font = Font(color="FFFFFF", bold=True)
            ws.column_dimensions["A"].width = 34
            ws.column_dimensions["B"].width = 44
            ws.column_dimensions["C"].width = 80
        for nom, _complet, df, number_format, files_un_decimal in fulls:
            _escriu_full_excel(writer, df, nom, number_format, files_un_decimal)
    towrite.seek(0)
    b64 = base64.b64encode(towrite.read()).decode("latin-1")
    n = len(fulls)
    ajut = f"Descarrega l'Excel d'aquest bloc ({n} {'taula' if n == 1 else 'taules'}, una per full)"
    return (f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="{nom_fitxer}">'
            f'<button class="download-button excel-pantalla-boto" title="{ajut}">⬇ Excel</button></a>')


def taula_bloc(html_fn, df, filename, number_format="#,##0", files_un_decimal=()):
    """Una taula d'un bloc: com pintar-la a pantalla (html_fn, que només s'executa si és la triada) i què porta el seu full
    d'Excel (df, nom de fitxer, format numèric i files amb un decimal; mateixos arguments que filedownload)."""
    if hasattr(df, "data"):
        df = df.data
    return (html_fn, df, filename, number_format, tuple(files_un_decimal))


def _etiqueta_periode(filename):
    base = filename.rsplit(".", 1)[0]
    if base.endswith("_variacio_anual"):
        return "Variació anual"
    if base.endswith("_anual") or base.startswith("Demografia_"):
        return "Anual"
    if re.search(r"_(19|20)\d{2}$", base):
        return "Mensual"
    return "Trimestral"


_BLOC_TAULES_N = [0]

# Files que ja són percentatges, tipus o índexs de variació: la seva variació s'expressa en punts (p.p.), no en %.
_FILA_NO_ABSOLUTA = re.compile(r"%|p\.p\.|tipus d'inter|euríbor|euribor|inflaci|competitivitat|\bigc\b|irav|índex de referència|ràtio|esforç|taxa|proporci|quota|variaci", re.I)


def _variacio_anual(df):
    """Variació respecte de l'any anterior d'una taula anual (files = indicadors, columnes = anys): en % per als indicadors en
    valors absoluts (recomptes, preus, superfícies) i en punts percentuals (p.p.) per als que ja són percentatges o tipus. Cada fila
    diu la seva unitat. None si la taula no té almenys dos anys o no en surt cap valor."""
    try:
        cols = sorted(df.columns, key=lambda c: int(str(c)))
    except (ValueError, TypeError):
        return None
    num = df[cols].apply(pd.to_numeric, errors="coerce")
    if num.shape[1] < 2:
        return None
    prev = num.shift(1, axis=1)
    pct = (num / prev.where(prev > 0) - 1) * 100
    pp = num - prev
    en_punts = bool(df.attrs.get("en_punts"))   # taules en % on les files són territoris i el nom no ho diu
    absolut = np.array([not en_punts and not _FILA_NO_ABSOLUTA.search(str(i)) for i in num.index])[:, None]
    out = pd.DataFrame(np.where(absolut, pct.to_numpy(), pp.to_numpy()), index=num.index, columns=num.columns).iloc[:, 1:].round(1)
    out.index = [f"{i} (var. {'%' if a else 'p.p.'})" for i, a in zip(num.index, absolut[:, 0])]
    return out if out.notna().any().any() else None


def mostra_bloc_taules(taules, variacio=True):
    """Un bloc de taules: una barra amb l'interruptor (Trimestral / Anual, només si n'hi ha més d'una) i, a la dreta, el botó
    d'Excel; a sota, només la taula triada. El botó descarrega TOTES les taules del bloc (un full per taula), també la que
    no es veu, així no depèn de quin interruptor hi hagi encès. Substitueix el parell «taula + botó Descarregar» de cada taula.
    `variacio=False` per als blocs les taules dels quals JA són variacions (p. ex. l'índex de preus de l'INE): sense la pestanya ni el
    full «Variació anual», perquè seria la variació d'una variació."""
    _BLOC_TAULES_N[0] += 1
    clau = f"bloc_taules_{_BLOC_TAULES_N[0]}"
    taules = list(taules)
    # Tercera pestanya: la variació anual de la taula anual (si n'hi ha, de files amb valors per calcular-la).
    anual = next((t for t in taules if t[2].endswith("_anual.xlsx") and not t[2].endswith("_variacio_anual.xlsx")), None) if variacio else None
    var = _variacio_anual(anual[1]) if anual is not None else None
    if var is not None:
        def _html_variacio(anual_html=anual[0], var=var):
            # La pantalla mostra els mateixos anys que la taula anual (l'Excel porta tots els de la variació).
            anys = [int(y) for y in re.findall(r">\s*((?:19|20)\d{2})\s*</th>", anual_html())]
            vista = var[[c for c in var.columns if not anys or int(c) >= min(anys)]]
            # A pantalla, la unitat va al costat de cada número (7,9 % / 1,2 p.p.) i s'treu de l'etiqueta de la fila; l'Excel conserva
            # els números tal qual i la unitat a l'etiqueta.
            unitats = ["p.p." if str(i).endswith("(var. p.p.)") else "%" for i in vista.index]
            noms = [re.sub(r" \(var\. (%|p\.p\.)\)$", "", str(i)) for i in vista.index]
            fmt = lambda v, u: "—" if pd.isna(v) else f"{v:,.1f}".replace(",", "\x00").replace(".", ",").replace("\x00", ".") + f" {u}"
            txt = pd.DataFrame([[fmt(v, u) for v in fila] for fila, u in zip(vista.to_numpy(), unitats)], index=noms, columns=vista.columns)
            return (txt.style.to_html()
                    + '<p style="font-size:0.85rem;opacity:0.75;margin:6px 0 0;">Variació respecte de l\'any anterior: en % per als indicadors en valors '
                      'absoluts i en punts percentuals (p.p.) per als que ja són percentatges o tipus.</p>')
        taules.append((_html_variacio, var, re.sub(r"_anual\.xlsx$", "_variacio_anual.xlsx", anual[2]), "0.0", ()))
    etiquetes = [_etiqueta_periode(t[2]) for t in taules]
    nom_fitxer = re.sub(r"_anual(?=\.xlsx$)", "", taules[0][2])
    boto = _build_excel_pantalla(tuple((f, df, nf, fu) for _h, df, f, nf, fu in taules), nom_fitxer, "")
    html_boto = f'<div class="excel-pantalla-barra">{boto}</div>'
    triada = 0
    if len(taules) > 1:
        esq, dre = st.columns((1, 1), vertical_alignment="center")
        with esq:
            if st.session_state.get(clau, 0) not in range(len(taules)):
                st.session_state.pop(clau, None)
            triada = st.radio("Període de la taula", range(len(taules)), format_func=lambda i: etiquetes[i], horizontal=True,
                              key=clau, label_visibility="collapsed")
        with dre:
            st.markdown(html_boto, unsafe_allow_html=True)
    else:
        st.markdown(html_boto, unsafe_allow_html=True)
    st.markdown(taules[triada][0](), unsafe_allow_html=True)


def filedownload(df, filename, number_format="#,##0", files_un_decimal=()):
    # Si rebem un Styler (table_trim / table_year), agafem les dades numèriques
    # crues (.data), que sí que són "hashables" per a la memòria cau.
    if hasattr(df, "data"):
        df = df.data
    return _build_download_href(df, filename, number_format, tuple(files_un_decimal))

# ========== PLOTLY HELPERS ==========
def _plotly_titol(text, per_linia=70):
    """Plotly no parteix els títols en línies ni els encongeix: els llargs es
    tallaven a mitja paraula ("Qualificacions provisionals de protecció oficial
    segons tipus de promotor" ocupava 456 px dins d'un gràfic de 357). Aquí es
    parteixen per paraules, i en línies EQUILIBRADES: repartir-ho a parts iguals
    evita l'orfe d'una sola paraula a la segona línia.

    Sobre el llindar de 70: el text fa uns 6,3 px per caràcter. A escriptori els
    gràfics van a dues columnes i mesuren 570-650 px, o sigui que hi caben 90-100
    caràcters i cap títol de l'app no hi arriba; el gràfic més estret és el del
    mòbil (375 px de pantalla -> 337 px de gràfic), on només n'hi caben 53.
    Amb 70 hi ha 15 títols més que queden a una línia a l'ordinador a canvi de
    sortir tallats al mòbil: és una decisió presa a consciència, prioritzant
    l'escriptori, no un descuit. Si algun dia es vol que no es talli mai enlloc,
    el valor segur és 52."""
    if not text:
        return text
    text = " ".join(str(text).split())
    if len(text) <= per_linia:
        return text
    n_linies = -(-len(text) // per_linia)      # sostre de la divisió
    objectiu = -(-len(text) // n_linies)       # llargada de línia equilibrada
    linies, actual = [], ""
    for paraula in text.split():
        if actual and len(actual) + 1 + len(paraula) > objectiu and len(linies) < n_linies - 1:
            linies.append(actual)
            actual = paraula
        else:
            actual = f"{actual} {paraula}".strip()
    if actual:
        linies.append(actual)
    return "<br>".join(linies)


def _plotly_layout(title_main, title_y, title_x=None, tickformat=",d", legend=None, **extra):
    """Layout comú per als gràfics go.Figure (title/eixos/llegenda/fons compartits)."""
    yaxis = dict(title=title_y, automargin=True)
    if tickformat:
        yaxis["tickformat"] = tickformat
    layout_kwargs = dict(
        # yanchor="top" + automargin: per defecte Plotly centra el títol sobre la vora
        # superior del contenidor, cosa que amb dues línies deixava la primera 12 px
        # per damunt del gràfic i es tallava. Ancorat a dalt creix cap avall i
        # l'automargin li reserva el marge que necessiti.
        title=dict(text=_plotly_titol(title_main), font=dict(size=13),
                   automargin=True, yanchor="top", y=0.97),
        yaxis=yaxis,
        legend=legend or dict(x=0, y=1.15, orientation="h"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        separators=",.",  # format espanyol: decimals amb coma, milers amb punt
    )
    if title_x is not None:
        xaxis = dict(title=title_x, automargin=True)
        if title_x == "Trimestre":
            xaxis.update(tickangle=-45, nticks=8)
        layout_kwargs["xaxis"] = xaxis
    layout_kwargs.update(extra)
    return go.Layout(**layout_kwargs)


def _plotly_sparse_ticks(index, max_ticks=10):
    values = list(index)
    if len(values) <= max_ticks:
        return None
    step = max(1, int(np.ceil(len(values) / max_ticks)))
    ticks = values[::step]
    # L'últim valor només s'afegeix si queda prou lluny de l'última marca. Abans
    # s'afegia sempre i, quan hi queia just al costat, les dues etiquetes girades
    # 45° se superposaven: mesurat -33 px entre "2026T1" i "2026T2", contra els
    # -7 px normals entre marques consecutives (que la inclinació ja absorbeix).
    darrer_tick = (len(ticks) - 1) * step
    if ticks[-1] != values[-1] and (len(values) - 1) - darrer_tick >= step / 2:
        ticks.append(values[-1])
    return ticks


@st.cache_data(show_spinner=False)
def line_plotly_pob(df, col, title_main, title_y, title_x="Any"):
    fig = px.line(
        df,
        x="Fecha",
        y=col,
        title=_plotly_titol(title_main),
        labels={"Fecha": title_x, col: title_y},
        color_discrete_sequence=[COLOR_TERRACOTA],
        markers=True
    )

    fig.update_layout(
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(font=dict(size=13)),
        separators=",.",  # format espanyol
    )
    fig.update_yaxes(tickformat=",d")
    return fig


@st.cache_data(show_spinner=False)
def line_plotly(table_n, selection_n, title_main, title_y, title_x="Trimestre", replace_0=False):
    plot_cat = table_n[selection_n]
    if replace_0==True:
        plot_cat = plot_cat.replace(0, np.nan)
    # Retall de cua sobre les columnes QUE ES DIBUIXEN, no sobre la taula sencera.
    # _sense_cua_buida() ja neteja la taula, però un gràfic en dibuixa un
    # subconjunt i aquest pot acabar abans: a Catalunya/Producció la fila 2026T1
    # existeix perquè les qualificacions d'HPO sí que hi tenen dada, mentre que
    # els habitatges iniciats i acabats per tipologia acaben al 2025T4 -- i px.area,
    # en apilar, pintava aquell buit com un 0 i el gràfic queia a zero al final.
    plot_cat = _sense_cua_buida(plot_cat)
    colors = colors_series(plot_cat.columns)
    # Trams de superfície: la rampa dona colors veïns que en línies es confonen, així que s'alterna el traç continu i el discontinu.
    trams = [c for c in plot_cat.columns if not str(c).strip().lower().startswith("sense ")]
    alterna = len(trams) >= 3 and all(re.search(r"\d\s*m\s?[²2]", str(c)) for c in trams)
    traces = []
    for i, col in enumerate(plot_cat.columns):
        # amb més sèries que colors (comparatives llargues) la segona volta va amb traç discontinu
        dash = ("solid", "dash", "dot")[(i // len(PLOTLY_PALETTE)) % 3]
        if alterna:
            dash = ("solid", "dash")[trams.index(col) % 2] if col in trams else "dot"
        trace = go.Scatter(
            x=plot_cat.index,
            y=plot_cat[col],
            mode='lines',
            name=col,
            line=dict(color=colors[i], dash=dash)
        )
        # Un valor entre dos buits no forma cap segment i no es veuria: només aquests porten un punt.
        amb_dada = plot_cat[col].notna()
        aillats = amb_dada & ~amb_dada.shift(1, fill_value=False) & ~amb_dada.shift(-1, fill_value=False)
        if aillats.any():
            trace.update(mode="lines+markers", marker=dict(color=colors[i], size=[7 if a else 0 for a in aillats], opacity=1, line=dict(width=0)))
        traces.append(trace)
    layout = _plotly_layout(title_main, title_y, title_x=title_x)
    fig = go.Figure(data=traces, layout=layout)
    if title_x == "Trimestre":
        tickvals = _plotly_sparse_ticks(plot_cat.index)
        if tickvals:
            fig.update_xaxes(tickmode="array", tickvals=tickvals, ticktext=[str(x) for x in tickvals], tickangle=-45)
    return fig

@st.cache_data(show_spinner=False)
def bar_plotly(table_n, selection_n, title_main, title_y, year_ini, year_fin=LAST_CLOSED_YEAR):
    table_n = table_n.reset_index()
    table_n["Any"] = table_n["Any"].astype(int)
    plot_cat = table_n[(table_n["Any"] >= year_ini) & (table_n["Any"] <= year_fin)][["Any"] + selection_n].set_index("Any")
    plot_cat = _sense_cua_buida(plot_cat)
    colors = colors_series(plot_cat.columns)
    traces = []
    for i, col in enumerate(plot_cat.columns):
        trace = go.Bar(
            x=plot_cat.index,
            y=plot_cat[col],
            name=col,
            marker=dict(color=colors[i])
        )
        traces.append(trace)
    layout = _plotly_layout(title_main, title_y, title_x="Any")
    fig = go.Figure(data=traces, layout=layout)
    return fig
@st.cache_data(show_spinner=False)
def stacked_bar_plotly(table_n, selection_n, title_main, title_y, year_ini, year_fin=LAST_CLOSED_YEAR):
    table_n = table_n.reset_index()
    table_n["Any"] = table_n["Any"].astype(int)
    plot_cat = table_n[(table_n["Any"] >= year_ini) & (table_n["Any"] <= year_fin)][["Any"] + selection_n].set_index("Any")
    plot_cat = _sense_cua_buida(plot_cat)
    colors = colors_series(plot_cat.columns)

    traces = []
    for i, col in enumerate(plot_cat.columns):
        trace = go.Bar(
            x=plot_cat.index,
            y=plot_cat[col],
            name=col,
            marker=dict(color=colors[i])
        )
        traces.append(trace)

    layout = _plotly_layout(title_main, title_y, title_x="Any", barmode='stack')

    fig = go.Figure(data=traces, layout=layout)
    return fig


def stacked_bar_mensual_plotly(table_n, selection_n, title_main, title_y, title_x="Data"):
    """Barres apilades al 100 % d'una sèrie MENSUAL les columnes de la qual ja sumen
    100 (p. ex. proporció d'hipoteques a tipus fix i variable). L'eix va de 0 a 100
    perquè la barra sempre arribi dalt del tot. Sense espai entre barres i amb una vora
    del mateix color: amb ~200 barres estretes, qualsevol buit es veia com una ratlla blanca."""
    plot_cat = _sense_cua_buida(table_n[selection_n])
    colors = colors_series(plot_cat.columns)
    traces = [
        go.Bar(x=plot_cat.index, y=plot_cat[col], name=col,
               marker=dict(color=colors[i], line=dict(color=colors[i], width=1.6)))
        for i, col in enumerate(plot_cat.columns)
    ]
    layout = _plotly_layout(title_main, title_y, title_x=title_x, tickformat=".0f", barmode="stack", bargap=0)
    fig = go.Figure(data=traces, layout=layout)
    fig.update_yaxes(range=[0, 100])
    return fig


def stacked_bar_100_plotly(table_n, selection_n, title_main, year_ini):
    """Barres apilades al 100 % d'una taula ANUAL les columnes de la qual ja sumen 100.
    A diferència de stacked_bar_plotly l'eix va de 0 a 100. Les columnes es diuen "% X" i
    la llegenda en mostra "X"."""
    plot_cat = _sense_cua_buida(table_n.loc[[a for a in table_n.index if int(a) >= year_ini], selection_n])
    noms = [c[2:] if c.startswith("% ") else c for c in selection_n]
    colors = colors_series(noms)
    traces = [
        go.Bar(x=plot_cat.index, y=plot_cat[col], name=nom,
               marker=dict(color=colors[i]),
               hovertemplate="%{x}: %{y:.1f} %<extra>" + nom + "</extra>")
        for i, (col, nom) in enumerate(zip(selection_n, noms))
    ]
    layout = _plotly_layout(title_main, "% de compravendes", title_x="Any", tickformat=".0f", barmode="stack")
    fig = go.Figure(data=traces, layout=layout)
    fig.update_yaxes(range=[0, 100], ticksuffix=" %")
    return fig


# ==========================================================================
# COMPRAVENDES SEGONS L'ADQUIRENT I LA SUPERFÍCIE (Agència de l'Habitatge de Catalunya)
# Desglossaments de les compravendes registrades que ja arriben a DT_terr: titularitat
# (persona física o jurídica), nacionalitat (nacionals o estrangers) i superfície de l'habitatge,
# per a Catalunya, les quatre províncies i "Barcelona ciutat". Vegeu
# _revisio_calculs/PLA_COMPRAVENDES_ADQUIRENT_I_SUPERFICIE.md.
# ==========================================================================
# (nom de la pestanya, codi de tipologia a les columnes trviv{n,s}...; None = nou + segona mà)
COMPRAVENDES_TIPOLOGIES = [("Total", None), ("Habitatge nou", "n"), ("Segona mà", "s")]
# Nom curt de la tipologia per als títols dels gràfics: amb "habitatge nou" els títols no hi cabien
# i es tallaven a mig gràfic.
COMPRAVENDES_TIP_CURT = {None: "total", "n": "nou", "s": "segona mà"}
# Les etiquetes de les categories (els noms de columna de les taules) no poden portar cap
# paraula de _NIVELL_PARAULES (p. ex. "superf"): són recomptes, i un 0 hi és un valor (0
# habitatges de menys de 40 m² en un trimestre), no "sense dada". Els títols de l'apartat i dels
# gràfics ("tema", "titol_linia") sí que poden dir "superfície": no són cap columna.
COMPRAVENDES_DESGLOSSAMENTS = [
    dict(clau="titularitat", titol="TITULARITAT DE L'ADQUIRENT", tema="titularitat de l'adquirent",
         categories=[("fisica", "Persona física"), ("juridica", "Persona jurídica")],
         linia=["Persona jurídica"], titol_linia="% de compravendes per persones jurídiques",
         comp_cat="Persona jurídica", comp_titol="% de compravendes per persones jurídiques"),
    dict(clau="nacionalitat", titol="NACIONALITAT DE L'ADQUIRENT", tema="nacionalitat de l'adquirent",
         categories=[("nacionals", "Nacionals"), ("estrangers", "Estrangers")],
         linia=["Estrangers"], titol_linia="% de compravendes per estrangers",
         comp_cat="Estrangers", comp_titol="% de compravendes per estrangers"),
    dict(clau="superficie", titol="SUPERFÍCIE DE L'HABITATGE", tema="superfície de l'habitatge",
         categories=[("menys40m2", "Menys de 40 m²"), ("40-70m2", "De 40 a 70 m²"),
                     ("70-90m2", "De 70 a 90 m²"), ("mes90m2", "Més de 90 m²")],
         linia=["Menys de 40 m²", "De 40 a 70 m²", "De 70 a 90 m²", "Més de 90 m²"],
         titol_linia="% de compravendes per superfície de l'habitatge",
         comp_cat="Més de 90 m²", comp_titol="% de compravendes de més de 90 m²"),
]
# Primer any de cada desglossament. La superfície comença el 2015: a l'Excel d'origen de l'Agència, el 1r trimestre del 2014 de la
# segona mà repeteix a «70-90 m²» la xifra de l'habitatge nou (i la diferència va a parar a «Sense dades»).
COMPRAVENDES_ANY_INICI = {"titularitat": 2014, "nacionalitat": 2014, "superficie": 2015}
# Territoris de la comparativa entre províncies que tenen aquests desglossaments (la font no els
# publica per àmbits territorials).
COMPARATIVA_PROVINCIES_DESGLOSSAMENT = ("Barcelona", "Girona", "Lleida", "Tarragona")
COMPRAVENDES_SENSE_DADES = "Sense dades"
COMPRAVENDES_TOTAL = "Total compravendes"


@st.cache_data(show_spinner=False)
def compravendes_desglossament(_dt_q, geo, tipologia, clau):
    """Taula trimestral (índex "Trimestre", des de COMPRAVENDES_ANY_INICI) i anual (índex "Any", només
    els anys amb els quatre trimestres) d'un desglossament: compravendes de cada categoria, el
    total i el % de cada categoria sobre el total.

    - Total de referència: nacionals + estrangers, que és igual a física + jurídica. Amb
      les compravendes que ja mostra l'app (trvivn_/trvivs_) hi ha diferències d'1 o 2 en
      pocs trimestres (2025T3-2026T1 a Catalunya, Barcelona i Tarragona): són fitxers
      diferents de l'Agència i es fa servir aquest total perquè els % sumin 100.
    - Les quatre mides no arriben al total: la font té una columna "Sense dades" que la ETL
      no exporta i que aquí es reconstrueix com total − mides (comprovat que coincideix amb
      la font en tots els territoris).
    - Tipologia None ("Total") = habitatge nou + segona mà.
    - L'anual es calcula sumant els trimestres (idèntic a DT_terr_y, comprovat en 1.248 de
      1.248 casos), i els % anuals surten dels totals de l'any, no de la mitjana dels
      trimestrals."""
    categories = next(d for d in COMPRAVENDES_DESGLOSSAMENTS if d["clau"] == clau)["categories"]
    q = _dt_q.assign(Trimestre=_dt_q["Trimestre"].astype(str)).set_index("Trimestre")
    q = q[q.index >= f"{COMPRAVENDES_ANY_INICI[clau]}T1"]
    tips = ["n", "s"] if tipologia is None else [tipologia]

    def serie(cat):
        cols = [f"trviv{t}{cat}_{geo}" for t in tips]
        if any(c not in q.columns for c in cols):
            return pd.Series(np.nan, index=q.index)
        return sum(pd.to_numeric(q[c], errors="coerce") for c in cols)

    total = serie("nacionals") + serie("estrangers")
    taula = pd.DataFrame({nom: serie(cat) for cat, nom in categories}, index=q.index)
    if clau == "superficie":
        taula[COMPRAVENDES_SENSE_DADES] = total - taula.sum(axis=1, min_count=len(categories))
    taula[COMPRAVENDES_TOTAL] = total
    taula = _sense_cua_buida(taula)
    anys = pd.Index(taula.index.str[:4], name="Any")
    complets = taula[COMPRAVENDES_TOTAL].notna().groupby(anys).sum() == 4
    anual = taula.groupby(anys).sum(min_count=1)
    anual = anual[complets.reindex(anual.index, fill_value=False)]
    for t in (taula, anual):
        for c in [c for c in t.columns if c != COMPRAVENDES_TOTAL]:
            t[f"% {c}"] = t[c] / t[COMPRAVENDES_TOTAL] * 100
    return taula, anual


def _compravendes_quotes_any(taula, any_sel, cats):
    """% i nombre de compravendes de cada categoria a l'any `any_sel`, i variació en punts
    percentuals. Un any en curs es compara amb els mateixos trimestres de l'any anterior
    (mateix criteri que la resta de targetes de l'app). Retorna None si l'any no té dades."""
    files = taula[taula.index.str.startswith(str(any_sel)) & taula[COMPRAVENDES_TOTAL].notna()]
    if files.empty:
        return None
    anterior = taula.reindex([f"{int(any_sel) - 1}{i[4:]}" for i in files.index])
    nombre = files[cats].sum()
    pct = nombre / files[COMPRAVENDES_TOTAL].sum() * 100
    if anterior[COMPRAVENDES_TOTAL].notna().all():
        dpp = pct - anterior[cats].sum() / anterior[COMPRAVENDES_TOTAL].sum() * 100
    else:
        dpp = pd.Series(np.nan, index=cats)
    return pct, nombre, dpp, len(files)


def _taula_desglossament_html(taula):
    """Les taules de l'app porten un sol nombre de decimals (format_dataframes); aquí hi
    conviuen recomptes (sense decimals) i percentatges (un decimal)."""
    df = taula.data if hasattr(taula, "data") else taula
    files_pct = [i for i in df.index if str(i).startswith("% ")]
    sty = df.style.format(thousands=".", decimal=",", precision=0, na_rep="—")
    if files_pct:
        sty = sty.format(subset=pd.IndexSlice[files_pct, :], thousands=".", decimal=",", precision=1, na_rep="—")
    return sty.to_html()


def mostra_compravendes_estrangers_registradors(any_sel):
    """Espanya: compravendes registrades amb adquirent estranger (nombre i % sobre el total), del trimestre i dels últims quatre."""
    dades = DT_terr.reindex(columns=[f"{p}_Nacional" for p in ("porcvivextregis", "porcvivextregis4t", "trvivtregis", "trvivextregis")])
    dades = dades.apply(pd.to_numeric, errors="coerce")
    dades.columns = ["quota", "quota4t", "total", "nombre"]
    dades.index = pd.Index(DT_terr["Trimestre"].astype(str), name="Trimestre")
    dades = dades.sort_index()
    if dades["quota"].notna().sum() == 0:
        st.caption("No hi ha dades registrals.")
        return
    # Els trimestres sense nombre d'estrangers publicat surten del % sobre les compravendes registrades.
    dades["nombre"] = dades["nombre"].fillna(dades["quota"] * dades["total"])
    dades["nombre4t"] = dades["nombre"].rolling(4).sum()
    dades[["quota", "quota4t"]] *= 100
    trimestre = dades.loc[f"{any_sel}T1":f"{any_sel}T4", "quota"].last_valid_index()

    if trimestre is not None:
        st.caption(f"{trimestre} · Compravendes d’habitatge amb adquirent de nacionalitat estrangera i pes sobre el total, segons el "
                   "Col·legi de Registradors.")
        anterior = f"{int(any_sel) - 1}{trimestre[4:]}"
        panells = []
        with targetes_agrupades(panells):
            for periode, col_n, col_q in ((trimestre, "nombre", "quota"), ("últims 4 trimestres", "nombre4t", "quota4t")):
                nombre, quota = dades.at[trimestre, col_n], dades.at[trimestre, col_q]
                if pd.isna(nombre) or pd.isna(quota):   # els últims 4 trimestres comencen més tard que la sèrie trimestral
                    continue
                nombre_ant, quota_ant = dades[col_n].get(anterior), dades[col_q].get(anterior)
                total, part = f"Compravendes per estrangers · {periode}", f"Quota · {periode}"
                panells.append((total, [(part, "% sobre el total")], "percentatge"))
                st_metric(total, int(round(nombre)),
                          delta=f"{(nombre / nombre_ant - 1) * 100:+.1f}%" if pd.notna(nombre_ant) and nombre_ant else None)
                st_metric(part, f"{quota:.2f} %", delta=f"{quota - quota_ant:+.2f} p.p." if pd.notna(quota_ant) else None,
                          delta_color="off")
        mapa_ccaa_estrangers(trimestre)

    historic = dades.loc[dades["quota"].first_valid_index():dades["quota"].last_valid_index()]
    esq, dre = st.columns(2)
    for columna, col, nom, titol, eix, sufix, format_y in (
            (esq, "nombre", "Compravendes per estrangers", "Evolució trimestral de les compravendes per estrangers",
             "Nombre de compravendes", "", ",.0f"),
            (dre, "quota", "% sobre el total", "Evolució trimestral del pes sobre el total de compravendes",
             "% de compravendes", " %", ".2f")):
        with columna:
            fig = line_plotly(historic[[col]].rename(columns={col: nom}), [nom], titol, eix)
            fig.update_layout(showlegend=False)
            fig.update_traces(hovertemplate="%{x} · %{y:" + format_y + "}" + sufix)
            fig.update_yaxes(ticksuffix=sufix)
            st_plotly_chart(fig, use_container_width=True, responsive=True)


_ZONES_REGISTRADORS = {
    "UnionEuropea": "Unió Europea", "RestoEuropa": "Resta d’Europa", "Africa": "Àfrica",
    "Asia": "Àsia", "AmericaDelSur": "Amèrica del Sud", "AmericaDelNorte": "Amèrica del Nord",
    "AmericaCentralYCaribe": "Amèrica Central i Carib", "Oceania": "Oceania",
}
_PAISOS_REGISTRADORS = {
    "Alemania": "Alemanya", "Argelia": "Algèria", "Argentina": "Argentina", "Belgica": "Bèlgica",
    "Bulgaria": "Bulgària", "China": "Xina", "Colombia": "Colòmbia", "Dinamarca": "Dinamarca",
    "EstadosUnidos": "Estats Units", "Finlandia": "Finlàndia", "Francia": "França",
    "Hungria": "Hongria", "Irlanda": "Irlanda", "Italia": "Itàlia", "Lituania": "Lituània",
    "Luxemburgo": "Luxemburg", "Marruecos": "Marroc", "Noruega": "Noruega", "PaisesBajos": "Països Baixos",
    "Pakistan": "Pakistan", "Polonia": "Polònia", "Portugal": "Portugal", "ReinoUnido": "Regne Unit",
    "RepublicaCheca": "Txèquia", "Rumania": "Romania", "Rusia": "Rússia", "Suecia": "Suècia",
    "Suiza": "Suïssa", "Ucrania": "Ucraïna", "Venezuela": "Veneçuela",
}


# Països (ISO-3) de cada zona del Col·legi de Registradors, per pintar el mapa del món (agrupació geogràfica de l'ONU: Mèxic va a
# Amèrica Central i Turquia a Àsia). Espanya no hi és: és on es compra.
_ISO_ZONES_REGISTRADORS = {
    "Unió Europea": "AUT BEL BGR HRV CYP CZE DNK EST FIN FRA DEU GRC HUN IRL ITA LVA LTU LUX MLT NLD POL PRT ROU SVK SVN SWE",
    "Resta d’Europa": "ALB AND BLR BIH CHE GBR ISL LIE MCO MDA MKD MNE NOR RUS SMR SRB UKR XKX",
    "Àfrica": "DZA AGO BEN BWA BFA BDI CMR CPV CAF TCD COM COG COD CIV DJI EGY GNQ ERI SWZ ETH GAB GMB GHA GIN GNB KEN LSO LBR LBY "
              "MDG MWI MLI MRT MUS MAR MOZ NAM NER NGA RWA STP SEN SYC SLE SOM ZAF SSD SDN TZA TGO TUN UGA ZMB ZWE ESH",
    "Àsia": "AFG ARM AZE BHR BGD BTN BRN KHM CHN GEO IND IDN IRN IRQ ISR JPN JOR KAZ KWT KGZ LAO LBN MYS MDV MNG MMR NPL PRK OMN "
            "PAK PSE PHL QAT SAU SGP KOR LKA SYR TWN TJK THA TLS TUR TKM ARE UZB VNM YEM",
    "Amèrica del Nord": "USA CAN GRL",
    "Amèrica Central i Carib": "MEX BLZ CRI SLV GTM HND NIC PAN CUB DOM HTI JAM TTO BHS BRB PRI ATG DMA GRD KNA LCA VCT",
    "Amèrica del Sud": "ARG BOL BRA CHL COL ECU GUY PRY PER SUR URY VEN",
    "Oceania": "AUS NZL PNG FJI SLB VUT NCL WSM TON KIR FSM MHL PLW NRU TUV",
}


def _rampa_mapa():
    """Cinc tons de terracota, de menys a més (a l'inrevés de claredat amb el tema fosc), i el color de la vora."""
    if st.session_state.get("theme", "light") == "dark":
        return ("#4A3326", "#6E4128", "#99552F", "#C9713F", "#FFB27A"), "rgba(255,255,255,0.25)"
    return ("#F6E1D4", "#ECBFA2", "#DB9369", "#C1571E", "#7A2F0A"), "rgba(255,255,255,0.9)"


def _escala_a_trams(colors):
    """colorscale de Plotly amb un tram pla per color (z = índex del color, zmin = -0,5 i zmax = n - 0,5)."""
    n = len(colors)
    return [pas for i, c in enumerate(colors) for pas in ((i / n, c), ((i + 1) / n, c))]


def _llista_mapa(noms, colors, quants, percentatges):
    """La llegenda amb xifres de sota o del costat d'un mapa: color, nom, nombre de compravendes i %."""
    files = "".join(
        f'<div style="display:flex;align-items:center;gap:8px;padding:3px 0;border-bottom:1px solid var(--app-border)">'
        f'<i style="flex:0 0 12px;height:12px;border-radius:3px;background:{c}"></i><span style="flex:1;text-align:left">{nom}</span>'
        f'<b style="white-space:nowrap">{q}</b><span style="flex:0 0 56px;text-align:right;white-space:nowrap">{p}</span></div>'
        for nom, c, q, p in zip(noms, colors, quants, percentatges))
    st.markdown(f'<div style="max-width:430px;margin:0 auto;padding-bottom:1rem;font-size:0.9rem">{files}</div>', unsafe_allow_html=True)


# Comunitats autònomes: nom a l'app, nom de la sèrie del Col·legi de Registradors i codis INE de les seves províncies.
_CCAA_REGISTRADORS = (
    ("Andalusia", "Andalucía", (4, 11, 14, 18, 21, 23, 29, 41)), ("Aragó", "Aragón", (22, 44, 50)),
    ("Astúries", "Asturias (Principado de)", (33,)), ("Illes Balears", "Balears (Illes)", (7,)), ("Canàries", "Canarias", (35, 38)),
    ("Cantàbria", "Cantabria", (39,)), ("Castella i Lleó", "Castilla y León", (5, 9, 24, 34, 37, 40, 42, 47, 49)),
    ("Castella-la Manxa", "Castilla-La Mancha", (2, 13, 16, 19, 45)), ("Catalunya", "Cataluña", (8, 17, 25, 43)),
    ("Comunitat Valenciana", "Comunitat Valenciana", (3, 12, 46)), ("Extremadura", "Extremadura", (6, 10)),
    ("Galícia", "Galicia", (15, 27, 32, 36)), ("Comunitat de Madrid", "Madrid (Comunidad de)", (28,)),
    ("Regió de Múrcia", "Murcia (Región de)", (30,)), ("Navarra", "Navarra (C. Foral de)", (31,)),
    ("País Basc", "País Vasco", (1, 20, 48)), ("La Rioja", "Rioja (La)", (26,)),
)


@st.cache_data(show_spinner=False)
def geojson_ccaa():
    """Contorns de les comunitats, ajuntant els de les províncies, amb les Canàries acostades a la Península."""
    from shapely.affinity import translate
    from shapely.geometry import mapping
    from shapely.geometry.polygon import orient
    from shapely.ops import unary_union
    provincies = dict(zip(shapefile_prov["codi"].astype(int), shapefile_prov.geometry))
    elements = []
    for nom, _serie, codis in _CCAA_REGISTRADORS:
        forma = unary_union([provincies[c] for c in codis]).buffer(0.01).buffer(-0.01)   # sense escletxes entre províncies
        if nom == "Canàries":
            forma = translate(forma, xoff=6.5, yoff=6.2)
        # Plotly (d3) vol les vores exteriors en sentit horari; al revés, pinta tot el món menys la comunitat.
        coords = [mapping(orient(p, sign=-1.0))["coordinates"] for p in getattr(forma, "geoms", [forma])]
        elements.append({"type": "Feature", "id": nom, "properties": {},
                         "geometry": {"type": "MultiPolygon", "coordinates": coords}})
    return {"type": "FeatureCollection", "features": elements}


def mapa_ccaa_estrangers(trimestre):
    """Mapa per comunitats: quin % de les compravendes del trimestre fan els estrangers i quantes són."""
    fila = DT_terr.loc[DT_terr["Trimestre"].astype(str) == trimestre]
    if fila.empty:
        return
    fila = fila.iloc[-1]
    dades = []
    for nom, serie, _codis in _CCAA_REGISTRADORS:
        quota = pd.to_numeric(fila.get(f"porcvivextregis_{serie}"), errors="coerce")
        total = pd.to_numeric(fila.get(f"trvivtregis_{serie}"), errors="coerce")
        if pd.notna(quota) and pd.notna(total):
            dades.append((nom, quota * 100, round(quota * total)))
    if not dades:   # les comunitats es publiquen des del 2022
        return
    dades.sort(key=lambda d: -d[1])
    noms = [d[0] for d in dades]
    rampa, vora = _rampa_mapa()
    z = [sum(d[1] >= tall for tall in (5, 10, 20, 30)) for d in dades]
    quants = [f"{int(d[2]):,}".replace(",", ".") for d in dades]
    percentatges = [f"{d[1]:.1f} %".replace(".", ",") for d in dades]
    fig = go.Figure(go.Choropleth(
        geojson=geojson_ccaa(), locations=noms, z=z, zmin=-0.5, zmax=len(rampa) - 0.5, colorscale=_escala_a_trams(rampa),
        showscale=False, marker_line_color=vora, marker_line_width=0.8,
        hovertext=[f"{n}<br>{p} de les compravendes<br>{q} per estrangers" for n, p, q in zip(noms, percentatges, quants)],
        hovertemplate="%{hovertext}<extra></extra>"),
        layout=_plotly_layout(f"Compra estrangera per comunitat autònoma · {trimestre}", "", tickformat=None, height=420,
                              margin=dict(l=0, r=0, t=40, b=0), dragmode=False))
    fig.update_geos(visible=False, projection_type="mercator", lonaxis_range=[-11.9, 4.5], lataxis_range=[33.6, 44],
                    bgcolor="rgba(0,0,0,0)")
    esq, dre = st.columns((3, 2))
    with esq:
        st_plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "scrollZoom": False, "responsive": True})
    with dre:
        _llista_mapa(noms, [rampa[i] for i in z], quants, percentatges)


def mapa_zones_origen(zones, nombres, trimestre):
    """Mapa del món amb cada país del color de la seva zona (com més compres, més intens) i, a sota, la xifra de cada zona. Les
    dades són per zona, no per país."""
    zones = zones.sort_values(ascending=False)
    rampa, vora = _rampa_mapa()
    colors = [rampa[sum(v >= tall for tall in (1, 5, 10, 25))] for v in zones]   # < 1 %, 1-5, 5-10, 10-25 i 25 % o més
    quants = [f"{int(nombres[z]):,}".replace(",", ".") for z in zones.index]
    percentatges = [f"{v:.1f} %".replace(".", ",") for v in zones]
    paisos, z, textos = [], [], []
    for i, nom in enumerate(zones.index):
        for iso in _ISO_ZONES_REGISTRADORS[nom].split():
            paisos.append(iso)
            z.append(i)
            textos.append(f"{nom}<br>{quants[i]} compravendes · {percentatges[i]}")
    n = len(zones)
    fig = go.Figure(go.Choropleth(locations=paisos, locationmode="ISO-3", z=z, zmin=-0.5, zmax=n - 0.5, colorscale=_escala_a_trams(colors),
                                  showscale=False, marker_line_color=vora, marker_line_width=0.4, hovertext=textos,
                                  hovertemplate="%{hovertext}<extra></extra>"),
                    layout=_plotly_layout(f"Compres per zona d’origen · {trimestre}", "", tickformat=None, height=285,
                                          margin=dict(l=0, r=0, t=40, b=0), dragmode=False))
    fig.update_geos(projection_type="natural earth", showframe=False, showcoastlines=False, showland=True,
                    landcolor="rgba(150,140,132,0.35)", showcountries=True, countrycolor=vora, bgcolor="rgba(0,0,0,0)",
                    lataxis_range=[-57, 80])
    st_plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "scrollZoom": False, "responsive": True})
    _llista_mapa(zones.index, colors, quants, percentatges)


def mostra_nacionalitats_registradors(any_sel, historic=False):
    etiquetes = {**_PAISOS_REGISTRADORS, **_ZONES_REGISTRADORS}
    columnes = {f"porcextregis{codi}_Nacional": nom for codi, nom in etiquetes.items()}
    dades = DT_terr.reindex(columns=list(columnes)).rename(columns=columnes)
    dades.index = pd.Index(DT_terr["Trimestre"].astype(str), name="Trimestre")
    dades = dades.apply(pd.to_numeric, errors="coerce").mul(100).sort_index()
    publicades = dades.dropna(how="all")
    if publicades.empty:
        st.info("No hi ha dades per nacionalitat.")
        return

    st.caption("Origen dels compradors estrangers a Espanya: compravendes d’habitatge i percentatge sobre el total de compres per "
               "estrangers, segons el Col·legi de Registradors.")
    estrangers = pd.to_numeric(DT_terr.set_index(DT_terr["Trimestre"].astype(str))["trvivextregis_Nacional"], errors="coerce")
    nombres = dades.mul(estrangers.reindex(dades.index) / 100, axis=0).round()
    banderes = {nom: Path("Resources/banderes") / f"{codi}.png" for codi, nom in _PAISOS_REGISTRADORS.items()}
    periodes = publicades.loc[f"{any_sel}T1":f"{any_sel}T4"].index
    if historic:
        mostra_historic_nacionalitats(dades, nombres, periodes, banderes)
        return
    if periodes.empty:
        st.info(f"No hi ha detall per nacionalitat per a l’any {any_sel}.")
        return
    trimestre = periodes[-1]
    paisos = dades.loc[trimestre].reindex(_PAISOS_REGISTRADORS.values()).dropna().sort_values(ascending=False)
    zones = dades.loc[trimestre].reindex(_ZONES_REGISTRADORS.values())
    zones_completes = zones.notna().all() and abs(zones.sum() - 100) <= 0.05
    if zones_completes and not paisos.empty:
        panell_paisos, panell_zones = st.columns(2)
    else:
        panell_paisos = panell_zones = st.container()

    if not paisos.empty:
        with panell_paisos:
            fig = go.Figure(go.Bar(x=paisos.tolist(), y=paisos.index.tolist(), orientation="h",
                                   marker_color=COLOR_TERRACOTA, customdata=nombres.loc[trimestre, paisos.index].tolist(),
                                   texttemplate="%{customdata:,.0f} · %{x:.2f} %", textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y} · %{customdata:,.0f} compravendes · %{x:.2f} %<extra></extra>"),
                            layout=_plotly_layout(f"Compres per nacionalitat · {trimestre}", "", tickformat=None,
                                                  height=160 + 24 * len(paisos), margin=dict(l=0, r=10, t=40, b=35)))
            escala = paisos.max() or 1
            for fila, nom in enumerate(paisos.index):
                fig.add_layout_image(source="data:image/png;base64," + _img_to_data_uri(banderes[nom]),
                                     xref="x", yref="y", x=-0.018 * escala, y=fila, xanchor="right", yanchor="middle",
                                     sizex=0.11 * escala, sizey=0.62, sizing="contain")
            fig.update_yaxes(autorange="reversed", dtick=1, categoryorder="array", categoryarray=paisos.index.tolist())
            fig.update_xaxes(range=[-0.15 * escala, 1.6 * escala], ticksuffix=" %")
            st_plotly_chart(fig, use_container_width=True, responsive=True)
            pes = f"{paisos.sum():.2f}".replace(".", ",")
            total_estrangers = f"{int(round(estrangers[trimestre])):,}".replace(",", ".")
            st.caption(f"Els {len(paisos)} països amb dada publicada representen el {pes} % de les {total_estrangers} compres estrangeres.")
    if zones_completes:
        with panell_zones:
            mapa_zones_origen(zones, nombres.loc[trimestre, zones.index], trimestre)

    if paisos.empty:
        st.caption(f"No hi ha detall per nacionalitat per al {trimestre}.")


def mostra_historic_nacionalitats(dades, nombres, periodes, banderes):
    historic = dades.loc[:, list(_PAISOS_REGISTRADORS.values())].dropna(axis=1, how="all")
    if historic.empty:
        return
    publicats = historic.dropna(how="all")
    historic = historic.loc[publicats.index[0]:publicats.index[-1]]
    disponibles = publicats.index.intersection(periodes)
    referencia = disponibles[-1] if len(disponibles) else publicats.index[-1]
    principals = publicats.loc[referencia].dropna().sort_values(ascending=False)
    # Mentre no es toca la tria, són els tres principals de l'any; un cop triats, es recorden encara que canviï l'any o la pestanya.
    clau = "registradors_paisos_historic"
    st.session_state[clau] = st.session_state.get(f"_mem_{clau}", principals.head(3).index.tolist())
    seleccio = st.multiselect("Nacionalitats a comparar", sorted(historic.columns), key=clau,
                              on_change=lambda: st.session_state.update({f"_mem_{clau}": list(st.session_state[clau])}))
    if seleccio:
        esq, dre = st.columns(2)
        for columna, taula, titol, eix, sufix, format_y in (
                (esq, nombres.loc[historic.index], "Compravendes per nacionalitat · Espanya", "Nombre de compravendes", "", ",.0f"),
                (dre, historic, "Pes sobre les compres estrangeres · Espanya", "% de les compres estrangeres", " %", ".2f")):
            with columna:
                fig = line_plotly(taula, seleccio, titol, eix)
                fig.update_traces(mode="lines+markers", marker_size=4, connectgaps=False,
                                  hovertemplate="%{x} · %{y:" + format_y + "}" + sufix)
                fig.update_yaxes(ticksuffix=sufix)
                fig.update_layout(showlegend=False)
                st_plotly_chart(fig, use_container_width=True, responsive=True)
        llegenda = []
        for traça in fig.data:
            uri = _img_to_data_uri(banderes[traça.name])
            tra = {"dash": "dashed", "dot": "dotted"}.get(traça.line.dash, "solid")   # amb més de 6 països els colors es repeteixen
            llegenda.append(f'<span style="display:inline-flex;align-items:center;gap:5px">'
                            f'<i style="width:22px;border-top:3px {tra} {traça.line.color}"></i>'
                            f'<img src="data:image/png;base64,{uri}" alt="" height="14"> {traça.name}</span>')
        st.markdown('<div style="display:flex;flex-wrap:wrap;gap:14px;padding-bottom:1.4rem">' + "".join(llegenda) + "</div>", unsafe_allow_html=True)


def mostra_compravendes_desglossament(geo, nom, any_sel, sufix_fitxer):
    """Bloc "Compravendes segons l'adquirent i la superfície" d'un territori: tres pestanyes
    (total, habitatge nou, segona mà) i, a cadascuna, els tres desglossaments amb targetes,
    taules trimestral i anual (amb Excel) i dos gràfics. `geo` és el nom del territori a les
    columnes de DT_terr ("Catalunya", "Barcelona ciutat"...) i `nom`, el que es mostra."""
    st.markdown("")
    st.subheader(f"COMPRAVENDES SEGONS L'ADQUIRENT I LA SUPERFÍCIE A {nom.upper()}")
    codi_fitxer = {None: "total", "n": "nou", "s": "segona_ma"}
    for nom_tip, tip, pestanya in pestanyes_tipologia(f"compravendes_{sufix_fitxer}"):
        if pestanya is None:
            continue
        with pestanya:
            for d in COMPRAVENDES_DESGLOSSAMENTS:
                taula, anual = compravendes_desglossament(DT_terr, geo, tip, d["clau"])
                cats = [n for _, n in d["categories"]] + ([COMPRAVENDES_SENSE_DADES] if d["clau"] == "superficie" else [])
                files_pct = tuple(f"% {c}" for c in cats)
                quotes = _compravendes_quotes_any(taula, any_sel, cats)
                # El panell porta el nom del desglossament i, al costat, cada categoria amb el seu pes. Sense xifra de total: la
                # suma de les categories no quadra exactament amb el total de compravendes de dalt (la font és una altra taula).
                with targetes_agrupades([{"total": (d["titol"].capitalize(), ""), "parts": [(c, c) for c in cats], "barres": "percentatge"}]):
                    for cat in cats:
                        if quotes is None:
                            st_metric(label=f"**{cat}**", value="No disponible")
                        else:
                            pct, nombre, dpp, _ = quotes
                            # round() abans de formatar: sense això una variació de -0,03 sortia "-0,0 p.p.".
                            variacio = None if pd.isna(dpp[cat]) else round(float(dpp[cat]), 1)
                            st_metric(
                                label=f"**{cat}** ({int(nombre[cat]):,})".replace(",", "."),
                                value=f"{pct[cat]:.1f} %",
                                delta=None if variacio is None else ("0.0 p.p." if variacio == 0 else f"{variacio:+.1f} p.p."),
                                delta_color="off",
                            )
                if quotes is not None and quotes[3] < 4:
                    st.caption(f"{any_sel}: dades dels {quotes[3]} primers trimestres, comparades amb el mateix període de {int(any_sel) - 1}. Entre parèntesis, el nombre de compravendes.")
                else:
                    st.caption(f"Entre parèntesis, el nombre de compravendes. La variació és en punts percentuals respecte de l'any anterior.")
                fitxer = f"Compravendes_{d['clau']}_{codi_fitxer[tip]}_{sufix_fitxer}"
                mostra_bloc_taules([
                    taula_bloc(lambda: _taula_desglossament_html(table_trim(taula, TAULES_PANTALLA_ANY_INICI, formated=False)), table_trim(taula, 2014, formated=False), f"{fitxer}.xlsx", files_un_decimal=files_pct),
                    taula_bloc(lambda: _taula_desglossament_html(table_year(anual, 2014, formated=False)), table_year(anual, 2014, formated=False), f"{fitxer}_anual.xlsx", files_un_decimal=files_pct),
                ])
                left_col, right_col = st.columns((1, 1))
                with left_col:
                    st_plotly_chart(stacked_bar_100_plotly(anual, list(files_pct), f"Distribució anual segons la {d['tema']} · {COMPRAVENDES_TIP_CURT[tip]}", 2014), use_container_width=True, responsive=True)
                with right_col:
                    fig = line_plotly(taula, [f"% {c}" for c in d["linia"]], f"{d['titol_linia']} · {COMPRAVENDES_TIP_CURT[tip]}", "% de compravendes")
                    fig.update_yaxes(tickformat=".0f", ticksuffix=" %")
                    fig.update_traces(hovertemplate="%{x}: %{y:.1f} %")
                    st_plotly_chart(fig, use_container_width=True, responsive=True)

def bar_plotly_comparativa_100_n(taula_pct, title_main, year_label):
    """100 % apilat per ubicació amb N categories (bar_plotly_comparativa_100 en porta dues).
    `taula_pct`: files = ubicacions, columnes = categories amb el seu % (cada fila suma 100)."""
    colors = colors_series(taula_pct.columns)
    traces = [
        go.Bar(x=taula_pct.index.tolist(), y=taula_pct[cat].values, name=cat,
               marker=dict(color=colors[i]),
               hovertemplate="%{x}: %{y:.1f} %<extra>" + cat + "</extra>")
        for i, cat in enumerate(taula_pct.columns)
    ]
    layout = _plotly_layout(f"{title_main} ({year_label})", "% de compravendes", barmode="stack", tickformat=".0f")
    fig = go.Figure(data=traces, layout=layout)
    fig.update_yaxes(range=[0, 100], ticksuffix=" %")
    return fig


def comparativa_compravendes_desglossament(locations, any_sel, etiqueta_singular, sufix_fitxer):
    """Apartat "Compravendes segons l'adquirent i la superfície" de la comparativa entre
    províncies: tres pestanyes (total, habitatge nou, segona mà) i, a cadascuna, els tres
    desglossaments (titularitat, nacionalitat i superfície) amb la taula anual del % clau per
    província (amb Excel), el repartiment de l'any seleccionat i l'evolució anual del % clau.
    Fa servir les mateixes dades que mostra_compravendes_desglossament, així que les xifres de
    cada província coincideixen amb les de la seva pantalla."""
    locs = [l for l in locations if l in COMPARATIVA_PROVINCIES_DESGLOSSAMENT]
    if len(locs) < 2:
        return
    codi_fitxer = {None: "total", "n": "nou", "s": "segona_ma"}
    st.markdown("**Compravendes segons l'adquirent i la superfície**")
    for nom_tip, tip, pestanya in pestanyes_tipologia(f"comparativa_{sufix_fitxer}"):
        if pestanya is None:
            continue
        with pestanya:
            for d in COMPRAVENDES_DESGLOSSAMENTS:
                cats = [n for _, n in d["categories"]] + ([COMPRAVENDES_SENSE_DADES] if d["clau"] == "superficie" else [])
                st.markdown(f'<div class="any-linia">{d["titol"]}</div>', unsafe_allow_html=True)
                dades = {loc: compravendes_desglossament(DT_terr, loc, tip, d["clau"]) for loc in locs}
                # % de cada categoria a l'any `any_sel` per província. La crida li passa un any
                # tancat, però si algun dia n'hi arriba un de parcial, la nota de sota ho explica.
                reparto, trimestres = {}, None
                for loc, (taula, _) in dades.items():
                    q = _compravendes_quotes_any(taula, any_sel, cats)
                    if q is not None:
                        reparto[loc] = q[0]
                        trimestres = q[3]
                # Evolució anual (anys complets) del % clau per província.
                evolucio = pd.DataFrame({loc: anual[f"% {d['comp_cat']}"] for loc, (_, anual) in dades.items()})
                evolucio_taula = evolucio.T
                evolucio_taula.attrs["en_punts"] = True
                fitxer = f"Comparativa_compravendes_{d['clau']}_{codi_fitxer[tip]}_{sufix_fitxer}"
                st.markdown(f"**{d['comp_titol']} per {etiqueta_singular}**")
                mostra_bloc_taules([
                    taula_bloc(lambda: comparativa_style_table(evolucio.T, precision=1).to_html(), evolucio_taula, f"{fitxer}_anual.xlsx", files_un_decimal=tuple(evolucio.columns)),
                ])
                left_col, right_col = st.columns((1, 1))
                with left_col:
                    if reparto:
                        st_plotly_chart(bar_plotly_comparativa_100_n(pd.DataFrame(reparto).T[cats], f"Distribució segons la {d['tema']} per {etiqueta_singular} · {COMPRAVENDES_TIP_CURT[tip]}", any_sel), use_container_width=True, responsive=True)
                    else:
                        st.info(f"No hi ha dades de {any_sel}.")
                with right_col:
                    fig = line_plotly(evolucio, list(evolucio.columns), f"{d['comp_titol']} · {COMPRAVENDES_TIP_CURT[tip]}", "% de compravendes", title_x="Any")
                    fig.update_yaxes(tickformat=".0f", ticksuffix=" %")
                    fig.update_traces(hovertemplate="%{x}: %{y:.1f} %")
                    st_plotly_chart(fig, use_container_width=True, responsive=True)
                if trimestres is not None and trimestres < 4:
                    st.caption(f"Repartiment de {any_sel}: dades dels {trimestres} primers trimestres. L'evolució anual només inclou anys complets.")

# ==========================================================================
# COMPARATIVA MULTI-UBICACIÓ (Comarques / Municipis / Districtes de Barcelona)
# A diferència de la resta de l'app (una sola ubicació, mètriques en columnes),
# aquí es compara UNA mètrica entre N ubicacions: les ubicacions passen a ser
# les columnes (per graficar, reutilitzant line_plotly/bar_plotly tal qual) o
# les files (per a les taules de pantalla/descàrrega, via .T).
# ==========================================================================
def comparativa_build_frames(prefixes, locations, col_names, min_year, annual=False, df_quarterly=None, df_annual=None):
    """Per cada ubicació, construeix la mateixa taula (tidy_Catalunya/_anual) que ja
    fan servir les seccions d'una sola ubicació, com a pas previ per combinar-les
    mètrica a mètrica amb comparativa_metric_table()."""
    df_quarterly = df_quarterly if df_quarterly is not None else DT_terr
    df_annual = df_annual if df_annual is not None else DT_terr_y
    frames = {}
    for loc in locations:
        cols_sel = concatenate_lists(prefixes, loc)
        if annual:
            upper = annual_upper_bound(f"{prefixes[0]}{loc}", df_annual=df_annual, df_quarterly=df_quarterly)
            frames[loc] = tidy_Catalunya_anual(df_annual, ["Fecha"] + cols_sel, min_year, upper, ["Any"] + col_names)
        else:
            frames[loc] = tidy_Catalunya(df_quarterly, ["Fecha"] + cols_sel, f"{min_year}-01-01", f"{max_year}-12-31", ["Data"] + col_names)
    return frames

def comparativa_metric_table(frames, metric):
    """De {ubicació: dataframe(mètriques)} a una única taula amb columnes = ubicacions,
    per a una mètrica concreta (índex = Trimestre o Any segons `frames`)."""
    return pd.DataFrame({loc: df[metric] for loc, df in frames.items() if metric in df.columns})

def comparativa_style_table(df, precision=0):
    """Mateix format espanyol (milers amb punt, decimals amb coma) que format_dataframes(),
    aplicat a una taula ja transposada (files=ubicacions, columnes=període).
    na_rep pel mateix motiu que a format_dataframes(): sense això, els períodes
    sense dada sortien com a "nan"."""
    return df.style.format(thousands=".", decimal=",", precision=precision, na_rep="—")

def comparativa_display_trim(t_trim, year_ini=TAULES_PANTALLA_ANY_INICI):
    """Retalla la taula trimestral (índex 'AAAATn') per a la PANTALLA: la descàrrega
    manté tot l'històric (t_trim sencer). Com que després es transposa, els trimestres
    acaben sent COLUMNES, així que s'arrenca al mateix any que la resta de taules de
    pantalla -- si no, aquesta taula tenia ~21 columnes de període a més de les que
    aporta cada municipi comparat."""
    return t_trim[t_trim.index >= f"{year_ini}T1"]

def bar_plotly_comparativa_anys(table_y, title_main, title_y_axis, year_actual, year_previous):
    """Barres agrupades PER UBICACIÓ (cada ubicació = 2 barres: any anterior/actual).
    A diferència de bar_plotly (x=Any, una barra per mètrica), aquí x=ubicació i
    cada any és una sèrie de color."""
    years = [str(y) for y in (year_previous, year_actual) if str(y) in table_y.index]
    colors = [COLOR_CONTEXT, COLOR_TERRACOTA]
    traces = []
    for i, y in enumerate(years):
        row = table_y.loc[y]
        traces.append(go.Bar(x=row.index.tolist(), y=row.values, name=y, marker=dict(color=colors[i % len(colors)])))
    layout = _plotly_layout(title_main, title_y_axis, barmode="group")
    return go.Figure(data=traces, layout=layout)

def comparativa_render_metric(frames_trim, frames_y, metric, unit_label, filename_prefix, geo_suffix, year_actual, year_previous, trimestral=True):
    """Pinta una mètrica de comparativa (taula trimestral+anual, descàrregues i gràfics):
    compartit per Comarques/Municipis/Districtes/Províncies-Àmbits, que només difereixen
    en `geo_suffix` (pel nom de fitxer) i en `year_actual`/`year_previous`."""
    t_any = comparativa_metric_table(frames_y, metric)
    t_trim = comparativa_metric_table(frames_trim, metric) if trimestral else None
    if t_any.isna().all(axis=None) and (t_trim is None or t_trim.isna().all(axis=None)):   # cap territori triat no té dades
        return
    st.markdown(f"**{metric}**")
    taules = []
    if trimestral:
        taules.append(taula_bloc(lambda: comparativa_style_table(comparativa_display_trim(t_trim).T).to_html(), t_trim.T, f"Comparativa_{filename_prefix}_{geo_suffix}.xlsx"))
    taules.append(taula_bloc(lambda: comparativa_style_table(t_any.T).to_html(), t_any.T, f"Comparativa_{filename_prefix}_{geo_suffix}_anual.xlsx"))
    mostra_bloc_taules(taules)
    if trimestral:
        left_col, right_col = st.columns((1, 1))
        with left_col:
            st_plotly_chart(line_plotly(t_trim, t_trim.columns.tolist(), f"Evolució trimestral — {metric}", unit_label), use_container_width=True, responsive=True)
        with right_col:
            st_plotly_chart(bar_plotly_comparativa_anys(t_any, f"Comparativa anual — {metric}", unit_label, year_actual, year_previous), use_container_width=True, responsive=True)
    else:
        st_plotly_chart(bar_plotly_comparativa_anys(t_any, f"Comparativa anual — {metric}", unit_label, year_actual, year_previous), use_container_width=True, responsive=True)

def nom_natural(nom):
    """Nom d'un municipi tal com es diu: el fitxer mestre porta l'article al final ("Hospitalet de Llobregat, l'", "Bisbal d'Empordà,
    la") i aquí surt al davant ("l'Hospitalet de Llobregat", "la Bisbal d'Empordà"). Només per mostrar i per cercar: els valors
    interns continuen sent els del mestre."""
    m = re.match(r"^(.*), (l'|la|el|les|els)$", str(nom))
    if not m:
        return nom
    return f"{m.group(2)}{'' if m.group(2).endswith(chr(39)) else ' '}{m.group(1)}"


def ancora_cerca():
    """Marca el desplegable que ve a continuació com a «de territori amb cerca»: el CSS (.selector-cerca-anchor) hi posa la lupa."""
    st.markdown('<div class="selector-cerca-anchor"></div>', unsafe_allow_html=True)


def selectbox_amb_memoria(label, opcions, key, per_defecte, cerca=False, **kwargs):
    """selectbox que recorda l'última tria encara que, durant un temps, no es pinti. Streamlit esborra l'estat d'un widget que no es
    dibuixa en una execució: a la comparativa s'amaguen els desplegables de l'individual i, sense memòria, en tornar-hi sempre sortiria
    el valor per defecte. La memòria és una clau pròpia (`_mem_<key>`) que també llegeix qui ha d'amagar el selector.
    La memòria es posa a l'estat del widget i NO a `index`: a Streamlit, un `index` que canvia crea un widget nou i es perdia
    una de cada dues tries."""
    opcions = list(opcions)
    if cerca:
        ancora_cerca()   # el desplegable ja filtra mentre s'escriu: la lupa ho fa evident
    if st.session_state.get(key) not in opcions:   # primer cop, o després d'haver estat amagat
        guardat = st.session_state.get(f"_mem_{key}", per_defecte)
        st.session_state[key] = guardat if guardat in opcions else (per_defecte if per_defecte in opcions else opcions[0])
    else:
        # Es torna a escriure: si la llista canvia (p. ex. els municipis d'una altra edició), Streamlit crea un widget nou i,
        # sense això, tornava a la primera opció.
        st.session_state[key] = st.session_state[key]
    valor = st.selectbox(label, opcions, key=key, **kwargs)
    st.session_state[f"_mem_{key}"] = valor
    return valor


def multiselect_amb_memoria(label, opcions, key, per_defecte, **kwargs):
    """multiselect de les comparatives que recorda la tria quan s'apaga l'interruptor (Streamlit esborra l'estat dels widgets que
    no es dibuixen). Si no hi havia almenys dos territoris triats, es comença amb `per_defecte` (el de la fitxa individual)."""
    opcions = list(opcions)
    if key not in st.session_state:
        guardats = [v for v in st.session_state.get(f"_mem_{key}", []) if v in opcions]
        st.session_state[key] = guardats if len(guardats) >= 2 else [v for v in per_defecte if v in opcions]
    else:
        st.session_state[key] = [v for v in st.session_state[key] if v in opcions]
    triats = st.multiselect(label, opcions, key=key, **kwargs)
    st.session_state[f"_mem_{key}"] = list(triats)
    return triats


COMPARATIVA_SECCIONS = ["Producció", "Qualificacions HPO", "Compravendes", "Preus", "Superfície"]


def comparativa_panell(clau, locations, geo_suffix, label_singular, df_quarterly=None, df_annual=None,
                       hpo=True, min_year_prod=2008, caption_prod=None, desglossament=False):
    """Comparativa entre territoris (Comarques / Municipis / Districtes / Províncies i àmbits): una barra de seccions i NOMÉS es
    pinta la secció triada (abans eren cinc seccions seguides, més de 30 gràfics a cada interacció). Cada secció fa exactament el
    mateix que abans. `hpo=False` (districtes) treu la secció de qualificacions; `desglossament=True` (províncies) afegeix, a
    Compravendes, el desglossament segons l'adquirent i la superfície."""
    year_actual, year_previous = LAST_CLOSED_YEAR, LAST_CLOSED_YEAR - 1
    kw = dict(df_quarterly=df_quarterly, df_annual=df_annual)
    seccions = [x for x in COMPARATIVA_SECCIONS if hpo or x != "Qualificacions HPO"]
    st.markdown('<div class="sel-centrat-anchor"></div>', unsafe_allow_html=True)
    seccio = st.radio("Secció de la comparativa", seccions, horizontal=True, key=f"{clau}_comparativa_seccio", label_visibility="collapsed")

    if seccio == "Producció":
        st.subheader("COMPARATIVA — PRODUCCIÓ: INICIATS I ACABATS")
        if caption_prod:
            st.caption(caption_prod)
        metriques = ["Habitatges iniciats", "Habitatges acabats"]
        frames = comparativa_build_frames(["iniviv_", "finviv_"], locations, metriques, min_year_prod, **kw)
        frames_y = comparativa_build_frames(["iniviv_", "finviv_"], locations, metriques, min_year_prod, annual=True, **kw)
        for m in metriques:
            comparativa_render_metric(frames, frames_y, m, "Nombre d'habitatges", m, geo_suffix, year_actual, year_previous)

    elif seccio == "Qualificacions HPO":
        st.subheader("COMPARATIVA — PRODUCCIÓ: QUALIFICACIONS HPO")
        st.caption("Les qualificacions d'HPO només es publiquen amb periodicitat anual.")
        metriques = ["Qualificacions provisionals d'HPO", "Qualificacions definitives d'HPO"]
        frames_y = comparativa_build_frames(["calprovgene_", "caldefgene_"], locations, metriques, 2008, annual=True, **kw)
        for m in metriques:
            comparativa_render_metric(None, frames_y, m, "Nombre de qualificacions", m, geo_suffix, year_actual, year_previous, trimestral=False)

    elif seccio == "Compravendes":
        st.subheader("COMPARATIVA — COMPRAVENDES")
        metriques = ["Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"]
        frames = comparativa_build_frames(["trvivt_", "trvivs_", "trvivn_"], locations, metriques, 2014, **kw)
        frames_y = comparativa_build_frames(["trvivt_", "trvivs_", "trvivn_"], locations, metriques, 2014, annual=True, **kw)
        for m in metriques:
            comparativa_render_metric(frames, frames_y, m, "Nombre de compravendes", m, geo_suffix, year_actual, year_previous)
        t_total = comparativa_metric_table(frames_y, metriques[0])
        t_segona = comparativa_metric_table(frames_y, metriques[1])
        t_nova = comparativa_metric_table(frames_y, metriques[2])
        # Any de referència de la proporció: l'últim any tancat (si la taula el té; si no, l'últim any disponible).
        any_ref = str(year_actual) if str(year_actual) in t_total.index else t_total.index[-1]
        pct_segona = (t_segona.loc[any_ref] / t_total.loc[any_ref] * 100).round(1)
        pct_nova = (t_nova.loc[any_ref] / t_total.loc[any_ref] * 100).round(1)
        st.markdown("**Proporció segona mà vs obra nova**")
        st_plotly_chart(bar_plotly_comparativa_100(pct_segona, pct_nova, "Segona mà", "Obra nova", f"Proporció de compravendes per {label_singular}", any_ref), use_container_width=True, responsive=True)
        if desglossament:
            comparativa_compravendes_desglossament(locations, int(any_ref), label_singular, geo_suffix)

    elif seccio == "Preus":
        st.subheader("COMPARATIVA — PREUS PER M² CONSTRUÏT")
        metriques = ["Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"]
        frames = comparativa_build_frames(["prvivt_", "prvivs_", "prvivn_"], locations, metriques, 2014, **kw)
        frames_y = comparativa_build_frames(["prvivt_", "prvivs_", "prvivn_"], locations, metriques, 2014, annual=True, **kw)
        for m in metriques:
            comparativa_render_metric(frames, frames_y, m, "€/m²", m, geo_suffix, year_actual, year_previous)

    else:
        st.subheader("COMPARATIVA — SUPERFÍCIE MITJANA")
        metriques = ["Superfície mitjana total", "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana d'habitatge nou"]
        frames = comparativa_build_frames(["supert_", "supers_", "supern_"], locations, metriques, 2014, **kw)
        frames_y = comparativa_build_frames(["supert_", "supers_", "supern_"], locations, metriques, 2014, annual=True, **kw)
        for m in metriques:
            comparativa_render_metric(frames, frames_y, m, "m²", m, geo_suffix, year_actual, year_previous)


def bar_plotly_comparativa_100(serie_a, serie_b, label_a, label_b, title_main, year_label):
    """100% apilat per ubicació (p. ex. proporció segona mà vs obra nova de compravendes)."""
    color_a, color_b = colors_series([label_a, label_b])
    traces = [
        go.Bar(x=serie_a.index.tolist(), y=serie_a.values, name=label_a, marker=dict(color=color_a)),
        go.Bar(x=serie_b.index.tolist(), y=serie_b.values, name=label_b, marker=dict(color=color_b)),
    ]
    layout = _plotly_layout(f"{title_main} ({year_label})", "%", barmode="stack", tickformat=",.0f")
    return go.Figure(data=traces, layout=layout)

@st.cache_data(show_spinner=False)
def area_plotly(table_n, selection_n, title_main, title_y, trim):
    plot_cat = table_n[table_n.index>=trim][selection_n]
    # Retall de cua sobre les columnes QUE ES DIBUIXEN, no sobre la taula sencera.
    # _sense_cua_buida() ja neteja la taula, però un gràfic en dibuixa un
    # subconjunt i aquest pot acabar abans: a Catalunya/Producció la fila 2026T1
    # existeix perquè les qualificacions d'HPO sí que hi tenen dada, mentre que
    # els habitatges iniciats i acabats per tipologia acaben al 2025T4 -- i px.area,
    # en apilar, pintava aquell buit com un 0 i el gràfic queia a zero al final.
    plot_cat = _sense_cua_buida(plot_cat)
    fig = px.area(
        plot_cat,
        x=plot_cat.index,
        y=plot_cat.columns,
        title=_plotly_titol(title_main),
        color_discrete_sequence=colors_series(plot_cat.columns),
    )
    fig.for_each_trace(lambda trace: trace.update(fillcolor=trace.line.color))
    fig.update_traces(opacity=0.9)   # amb 0,4 els tons de la rampa de superfícies no es distingien
    fig.update_layout(
        _plotly_layout(
            title_main,
            title_y,
            title_x="Trimestre",
            legend=dict(x=0, y=1.18, orientation="h"),
            barmode="stack",
        )
    )
    tickvals = _plotly_sparse_ticks(plot_cat.index)
    if tickvals:
        fig.update_xaxes(tickmode="array", tickvals=tickvals, ticktext=[str(x) for x in tickvals], tickangle=-45)
    fig.update_layout(legend_title_text="")
    return fig

@st.cache_data(show_spinner=False)
def bar_plotly_demografia(table_n, selection_n, title_main, title_y, year_ini, year_fin=LAST_CLOSED_YEAR):
    table_n = table_n.reset_index()
    table_n["Any"] = table_n["Any"].astype(int)
    plot_cat = table_n[(table_n["Any"] >= year_ini) & (table_n["Any"] <= year_fin)][["Any"] + selection_n].set_index("Any")
    plot_cat = _sense_cua_buida(plot_cat)
    colors = colors_series(plot_cat.columns)
    traces = []
    for i, col in enumerate(plot_cat.columns):
        trace = go.Bar(
            x=plot_cat.index,
            y=plot_cat[col],
            name=col,
            text=plot_cat[col],
            # Sense color de text fix: Plotly tria automàticament blanc o negre segons
            # el color de la barra. Abans estava fixat a blanc i, sobre les barres
            # clares de la paleta, el contrast era de 2,97:1 (il·legible).
            marker=dict(color=colors[i]),
        )
        traces.append(trace)
    layout = _plotly_layout(title_main, title_y, title_x="Any")
    fig = go.Figure(data=traces, layout=layout)
    return fig

@st.cache_data(show_spinner=False)
def donut_plotly_demografia(table_n, selection_n, title_main, title_y):
    plot_cat = table_n[selection_n]
    plot_cat = plot_cat.set_index("Tamany").sort_index()
    colors = rampa_ordinal(len(plot_cat))   # grandària de la llar: categories amb ordre
    traces = []
    for i, col in enumerate(plot_cat.columns):
        trace = go.Pie(
            labels=plot_cat.index,
            values=plot_cat[col],
            name=col,
            hole=0.5,
            sort=False,
            direction="clockwise",
            marker=dict(colors=colors)
        )
        traces.append(trace)
    layout = _plotly_layout(title_main, title_y, tickformat=None)
    fig = go.Figure(data=traces, layout=layout)
    return fig

@st.cache_data(show_spinner=False)
def table_monthly(data_ori, year_ini, rounded=True):
    # `rounded` es manté per compatibilitat: les dades no s'arrodoneixen mai (només el format de pantalla i el de l'Excel). Arrodonir
    # abans de formatar donava dobles arrodoniments (909,47 -> 909,5 -> 910) i Excels amb menys precisió que la font.
    data_ori = data_ori.reset_index()
    month_mapping_catalan = {
        1: 'Gener',
        2: 'Febrer',
        3: 'Març',
        4: 'Abril',
        5: 'Maig',
        6: 'Juny',
        7: 'Juliol',
        8: 'Agost',
        9: 'Setembre',
        10: 'Octubre',
        11: 'Novembre',
        12: 'Desembre'
    }

    try:
        output_data = data_ori[data_ori["Data"]>=pd.to_datetime(str(year_ini)+"/01/01", format="%Y/%m/%d")]
        output_data['Mes'] = output_data['Data'].dt.month.map(month_mapping_catalan)
        output_data = output_data.drop(["Fecha", "Data"], axis=1).set_index("Mes").reset_index().T
        output_data.columns = output_data.iloc[0,:]
        output_data = output_data.iloc[1:,:]
    except KeyError:
        output_data = data_ori[data_ori["Fecha"]>=pd.to_datetime(str(year_ini)+"/01/01", format="%Y/%m/%d")]
        output_data['Mes'] = output_data['Fecha'].dt.month.map(month_mapping_catalan)
        output_data = output_data.drop(["Fecha", "index"], axis=1).set_index("Mes").reset_index().T
        output_data.columns = output_data.iloc[0,:]
        output_data = output_data.iloc[1:,:]
    output_data.attrs["excel_decimals"] = True
    return(output_data)

def format_dataframes(df, style_n):
    # Format espanyol: milers amb punt i decimals amb coma (style_n=True -> 0 decimals; False -> 1 decimal)
    # na_rep="—": sense això, pandas escrivia literalment "nan" a les cel·les sense dada
    # (p.ex. el trimestre en curs, publicat a mitges: les qualificacions d'HPO ja hi són
    # però els habitatges iniciats/acabats encara no). Afecta totes les taules de l'app.
    if style_n==True:
        return(df.style.format(thousands=".", decimal=",", precision=0, na_rep="—"))
    else:
        return(df.style.format(thousands=".", decimal=",", precision=1, na_rep="—"))



# Paraules que identifiquen un indicador de NIVELL, on un 0 és impossible i per tant
# vol dir que la font no ho ha publicat: preus, rendes, superfícies, tipus d'interès,
# índexs, costos de construcció i les magnituds del mercat laboral. Tota la resta són
# RECOMPTES -- habitatges iniciats i acabats, compravendes, contractes, qualificacions
# d'HPO, hipoteques -- i allà un 0 és un valor: aquell trimestre no se'n va fer cap.
_NIVELL_PARAULES = (
    "preu", "renda", "rende", "superf", "euríbor", "euribor", "tipus d'interès",
    "ipc", "igc", "irav", "índex", "index", "taxa", "esforç",
    "cost", "mitjaneres", "nau industrial",
    "població ocupada", "població activa", "població desocupada", "població inactiva",
    "ocupació del sector",
    "afiliats", "atur registrat", "consum de ciment",
    "proporció d'hipoteques",
)


def _zero_es_dada(etiqueta):
    """Un 0 en aquesta columna és un valor (True) o vol dir "sense dada" (False)?

    Es decideix pel nom de la columna perquè table_trim() només rep la taula ja
    tidificada, sense la taula anual amb què _operacio_any_obert() calibra. S'ha
    comprovat que la regla coincideix amb aquella calibració a totes les columnes
    on es poden comparar les dues."""
    nom = str(etiqueta).lower()
    # La superfície de sòl transmesa se suma (és el que s'ha venut al trimestre), no és una mitjana com la superfície d'un habitatge.
    if nom.startswith("superfície transmesa"):
        return True
    return not any(p in nom for p in _NIVELL_PARAULES)


def table_trim(data_ori, year_ini, rounded=False, formated=True, zero_es_dada=False):
    data_ori = data_ori.reset_index()
    data_ori["Any"] = data_ori["Trimestre"].str.split("T").str[0]
    data_ori["Trimestre"] = data_ori["Trimestre"].str.split("T").str[1]
    data_ori["Trimestre"] = data_ori["Trimestre"] + "T"
    data_ori = data_ori[data_ori["Any"]>=str(year_ini)]
    # Abans es convertia TOT 0 en "sense dada", i a les taules de producció municipal
    # això eren 1.674 cel·les de 6.784 (el 24,7%) que sortien com un guió quan el
    # valor real era zero: aquell trimestre el poble no va iniciar cap habitatge.
    # Ara només es fa a les columnes on un 0 seria impossible.
    _cols_nivell = [] if zero_es_dada else [c for c in data_ori.columns
                                            if c not in ("Any", "Trimestre") and not _zero_es_dada(c)]
    if _cols_nivell:
        data_ori[_cols_nivell] = data_ori[_cols_nivell].replace(0, np.nan)
    output_data = data_ori.set_index(["Any", "Trimestre"]).T#.dropna(axis=1, how="all")
    # Es descarten TOTES les columnes buides del final, no només l'última: si en
    # queden dues seguides (passa quan la font encara no ha publicat el trimestre),
    # abans se n'esborrava una i l'altra sortia com una columna sencera de guions.
    while output_data.shape[1] and output_data.iloc[:, -1].isna().all():
        output_data = output_data.iloc[:, :-1]
    output_data = output_data.copy()
    if formated != True:   # taules amb decimals a pantalla: l'Excel també els ha d'ensenyar
        output_data.attrs["excel_decimals"] = True

    if formated==True:
        return(format_dataframes(output_data, True))
    else:
        return(format_dataframes(output_data, False))


def table_year(data_ori, year_ini, rounded=False, formated=True):
    data_ori = data_ori.reset_index()
    data_output = data_ori[data_ori["Any"]>=str(year_ini)].T
    data_output.columns = data_output.iloc[0,:]
    data_output = data_output.iloc[1:,:]
    if formated != True:
        data_output.attrs["excel_decimals"] = True
    if formated==True:   
        return(format_dataframes(data_output, True))
    else:
        return(format_dataframes(data_output, False))

@st.cache_resource(show_spinner=False)
def load_shp(p):
    s=gpd.read_file(p);
    s["nom_muni"]=s["nom_muni"].astype(str)
    s["codiine"] = s["codiine"].astype(int)
    s["geometry"]=s.geometry.simplify(8e-4, preserve_topology=True)
    # Única càrrega del shapefile per a tota l'app: abans l'Estudi d'Oferta el tornava a
    # llegir i simplificar pel seu compte (~7 s més a cada arrencada i una segona còpia en
    # memòria). "municipi" és la clau que fa servir l'Estudi d'Oferta (el codi INE de 5
    # xifres, no el "municipi" de 6 xifres que porta el fitxer). La resta de columnes del
    # fitxer (codi_costa, codi_cadas...) no les fa servir ningú i viatjaven al navegador
    # dins del GeoJSON de cada mapa.
    s["municipi"] = s["codiine"]
    return s[["codiine", "municipi", "nom_muni", "geometry"]]
load_shp = auto_spinner(load_shp)
shapefile_mun = load_shp(SHAPEFILE_MUN)

# ---- Mapa d'Espanya per províncies ------------------------------------------------------------
# Les 50 províncies amb codi INE (Resources/JSON/provincies_espanya.geojson: les de
# Z:/ESTUDIS/Dades/Scripts/Shapefiles/Provincias.geojson simplificades a ~1 km; sense Ceuta ni
# Melilla, que no hi són a la font). Les sèries provincials de DT_terr_y porten el nom segons cada
# font (MIVAU, INE, Foment) i s'enllacen amb el codi per nom normalitzat + àlies.
SHAPEFILE_PROV = "Resources/JSON/provincies_espanya.geojson"

_PROV_ES_NOMS = {
    1: "Alava", 2: "Albacete", 3: "Alicante", 4: "Almeria", 5: "Avila", 6: "Badajoz", 7: "Balears", 8: "Barcelona",
    9: "Burgos", 10: "Caceres", 11: "Cadiz", 12: "Castellon", 13: "Ciudad Real", 14: "Cordoba", 15: "A Coruna",
    16: "Cuenca", 17: "Girona", 18: "Granada", 19: "Guadalajara", 20: "Guipuzcoa", 21: "Huelva", 22: "Huesca",
    23: "Jaen", 24: "Leon", 25: "Lleida", 26: "La Rioja", 27: "Lugo", 28: "Madrid", 29: "Malaga", 30: "Murcia",
    31: "Navarra", 32: "Ourense", 33: "Asturias", 34: "Palencia", 35: "Las Palmas", 36: "Pontevedra", 37: "Salamanca",
    38: "Santa Cruz de Tenerife", 39: "Cantabria", 40: "Segovia", 41: "Sevilla", 42: "Soria", 43: "Tarragona",
    44: "Teruel", 45: "Toledo", 46: "Valencia", 47: "Valladolid", 48: "Vizcaya", 49: "Zamora", 50: "Zaragoza",
}
_PROV_ES_ALIES = {
    1: ["araba/alava", "araba"], 3: ["alicante/alacant"], 7: ["balears, illes", "balears (illes)", "illes balears"],
    12: ["castellon/castello"], 15: ["coruna, a", "coruna (a)"], 20: ["gipuzkoa"], 26: ["rioja, la", "rioja (la)"],
    28: ["madrid, comunidad de", "madrid (comunidad de)"], 30: ["murcia, region de", "murcia (region de)"],
    31: ["navarra, comunidad foral de", "navarra (c. foral de)", "navarra (comunidad foral de)"],
    33: ["asturias, principado de", "asturias (principado de)", "asturias (principado de )"],
    35: ["palmas, las", "palmas (las)"], 38: ["santa cruz tenerife"], 46: ["valencia/valencia"], 48: ["bizkaia"],
}


def _norm_nom_prov(nom):
    nom = unicodedata.normalize("NFKD", str(nom)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "", nom)


_PROV_ES_PER_NOM = {_norm_nom_prov(n): c for c, n in _PROV_ES_NOMS.items()}
_PROV_ES_EXACTE = set(_PROV_ES_PER_NOM)   # noms de província sense àlies
_PROV_ES_PER_NOM.update({_norm_nom_prov(a): c for c, l in _PROV_ES_ALIES.items() for a in l})


@st.cache_resource(show_spinner=False)
def load_shp_prov(p):
    s = gpd.read_file(p)
    s["codi"] = s["codi"].astype(int)
    return s[["codi", "nom", "geometry"]]
shapefile_prov = load_shp_prov(SHAPEFILE_PROV)


# Indicadors provincials d'Espanya (mapa interactiu i secció Espanya > Províncies): etiqueta ->
# (prefix de les sèries de DT_terr_y, font). Només n'hi ha vuit: són les sèries per província que fa
# servir l'app (la resta d'indicadors d'Espanya són nacionals o per comunitat autònoma).
PROV_ES_INDICADORS = {
    "Habitatges iniciats": ("inivivmivau_", FONTS_INDICADORS["Espanya"]["Producció"]),
    "Qualificacions provisionals d'HPO": ("calprov_", FONTS_INDICADORS["Espanya"]["Producció"]),
    "Compravendes totals": ("trvivtine_", FONTS_INDICADORS["Espanya"]["Compravendes"]),
    "Compravendes d'obra nova": ("trvivnine_", FONTS_INDICADORS["Espanya"]["Compravendes"]),
    "Compravendes de segona mà": ("trvivsine_", FONTS_INDICADORS["Espanya"]["Compravendes"]),
    "Preu de l'habitatge lliure per m²": ("prvivlfom_", "MIVAU (valor tasat)"),
    "Transaccions de sòl": ("trsolfom_", FONTS_INDICADORS["Espanya"]["Sòl"]),
    "Preu mitjà del sòl per m²": ("prsolfom_", FONTS_INDICADORS["Espanya"]["Sòl"]),
}


_PROV_ES_UNIPROVINCIALS = {7, 26, 28, 30, 31, 33, 39}


def _prov_es_columnes(df, var_prefix):
    """{codi INE de la província: nom de la columna de DT_terr_y} per a un prefix.
    Als noms de l'INE, `_x` és la comunitat autònoma i `_y` la província (a les uniprovincials);
    només es fan servir les províncies. Primer es llegeixen les columnes amb un àlies (p. ex.
    "Madrid, Comunidad de") i després les que duen el nom de la província tal qual ("Madrid"),
    perquè a les uniprovincials guanyi sempre la sèrie provincial si la font n'ofereix les dues."""
    columnes = {}
    for exacte in (False, True):
        for col in df.columns:
            if not col.startswith(var_prefix) or col.endswith("_x"):
                continue
            nom_norm = _norm_nom_prov(re.sub(r"_y$", "", col[len(var_prefix):]))
            codi = _PROV_ES_PER_NOM.get(nom_norm)
            if codi is not None and (nom_norm in _PROV_ES_EXACTE) == exacte:
                columnes[codi] = col
    # Balears, Cantàbria i La Rioja només porten les compravendes com a comunitat autònoma (`_x`), que és la mateixa província.
    for col in df.columns:
        if col.startswith(var_prefix) and col.endswith("_x"):
            codi = _PROV_ES_PER_NOM.get(_norm_nom_prov(col[len(var_prefix):-2]))
            if codi in _PROV_ES_UNIPROVINCIALS:
                columnes.setdefault(codi, col)
    return columnes


@st.cache_data(show_spinner=False, max_entries=16)
def serie_prov_es(_DT_terr_y, var_prefix, name_var_prefix=None):
    """Sèrie anual de les 50 províncies d'un indicador de DT_terr_y: índex = any (enter), una
    columna per codi INE de província. Als nivells (preus) un 0 vol dir "sense dada" i es deixa
    buit; als recomptes un 0 és un valor (mateix criteri que les taules, vegeu _zero_es_dada)."""
    name_var_prefix = name_var_prefix if name_var_prefix is not None else var_prefix
    anys = pd.to_numeric(_DT_terr_y["Fecha"], errors="coerce")
    columnes = _prov_es_columnes(_DT_terr_y, var_prefix)
    out = pd.DataFrame(
        {codi: pd.to_numeric(_DT_terr_y[col], errors="coerce").to_numpy() for codi, col in sorted(columnes.items())},
        index=anys.to_numpy(),
    )
    out = out[out.index.notna()]
    out.index = out.index.astype(int)
    out.index.name = "Any"
    if not _zero_es_dada(name_var_prefix):
        out = out.replace(0, np.nan)
    return out


@st.cache_data(show_spinner=False, max_entries=64)
def tmp_map_prov(_DT_terr_y, _shapefile_prov, var_prefix, any, name_var_prefix=None):
    """Valor anual de cada província (50) d'un indicador de DT_terr_y, amb la mateixa forma que
    tmp_map (columnes nom_muni, valor, valor_fmt, geometry) perquè el dibuixi el mateix mapa."""
    serie = serie_prov_es(_DT_terr_y, var_prefix, name_var_prefix)
    valors = serie.loc[int(any)] if int(any) in serie.index else pd.Series(dtype=float)
    out = _shapefile_prov.copy()
    out["valor"] = out["codi"].map(valors)
    out["nom_muni"] = out["nom"]
    out["valor_fmt"] = out["valor"].map(lambda x: f"{x:,.0f}".replace(",", ".") if pd.notnull(x) else "Sense dades")
    return out

@st.cache_data(show_spinner=False, max_entries=64)
def tmp_map(_DT_mun_y, _shapefile_mun, _maestro_mun, var_prefix, any, fecha_col="Fecha", name_var_prefix=None):
    name_var_prefix = name_var_prefix if name_var_prefix is not None else var_prefix
    cols = _DT_mun_y.filter(regex=f"^{var_prefix}").columns
    df_long = (
        _DT_mun_y[[fecha_col] + list(cols)]
        .melt(id_vars=fecha_col, value_vars=cols,
              var_name="variable", value_name="valor")
    )
    df_long["nom_muni"] = df_long["variable"].str.replace(var_prefix, "", regex=False)
    df_long[fecha_col] = pd.to_numeric(df_long[fecha_col], errors="coerce")
    df_long = df_long[df_long[fecha_col] == int(any)][["nom_muni", "valor"]].copy()
    df_long["valor"] = pd.to_numeric(df_long["valor"], errors="coerce")
    df_long = df_long.merge(
        _maestro_mun[["Codi", "Municipi"]],
        left_on="nom_muni",
        right_on="Municipi",
        how="left"
    ).dropna(subset=["Codi"])
    df_long["Codi"] = df_long["Codi"].astype(int)
    # Mateix criteri que a les taules: als recomptes un 0 és un valor (aquell
    # municipi no en va fer cap aquell any) i s'ha de poder pintar; als nivells
    # (preus, rendes, superfícies) un 0 és impossible i vol dir que no s'ha
    # publicat, així que es queda com "Sense dades".
    if not _zero_es_dada(name_var_prefix):
        df_long["valor"] = df_long["valor"].replace(0, np.nan)
    output = _shapefile_mun.merge(
        df_long[["Codi", "valor"]],
        left_on="codiine",
        right_on="Codi",
        how="left"
    )
    # El shapefile és anterior a alguns canvis de nom (p. ex. «Sant Carles de la Ràpita», avui la Ràpita): al mapa hi surt el del mestre.
    noms = _maestro_mun.assign(Codi=pd.to_numeric(_maestro_mun["Codi"], errors="coerce")).dropna(subset=["Codi"])
    noms = pd.Series(noms["Municipi"].map(nom_natural).values, index=noms["Codi"].astype(int).values)
    noms = noms[~noms.index.duplicated()]
    output["nom_muni"] = output["codiine"].map(noms).fillna(output["nom_muni"])
    output["valor_fmt"] = output["valor"].map(lambda x: f"{x:,.0f}".replace(",", ".") if pd.notnull(x) else "Sense dades")
    return output


@st.cache_data(show_spinner=False)
def _municipis_mes_propers(selected_mun, n=10):
    """Els `n` municipis de Catalunya geogràficament més propers a `selected_mun`
    (centroide del polígon municipal, shapefile_mun reprojectat a EPSG:25831 per
    tenir distàncies reals en metres), SENSE restringir a la mateixa comarca —
    el criteri és només distància real. El mateix `selected_mun` sempre és el
    primer de la llista. Retorna [selected_mun] si no es troba al shapefile.

    Es filtra abans als municipis amb ADD == "SI" a maestro_mun (el mateix
    subconjunt que ja fa servir el desplegable de Municipis i que és l'únic
    que existeix a DT_mun/DT_mun_y): si no es filtrés, sortirien municipis
    petits sense dades ("ADD" == "NO") que després es descartarien en
    silenci a _build_yearly_tables_mun, deixant menys de `n` columnes a la
    taula final."""
    tracked = set(maestro_mun.loc[maestro_mun["ADD"] == "SI", "Municipi"].astype(str)) | {selected_mun}
    # El shapefile porta els noms de l'ICGC ("el Masnou", "Castell-Platja d'Aro"), diferents
    # dels del maestro ("Masnou, el") a 21 municipis ADD=SI: per nom no els trobava i la seva
    # fitxa quedava sense comparativa de municipis propers (ni sortien com a propers dels
    # altres). S'enllaça pel codi INE, que coincideix als 947 municipis, i es treballa amb
    # els noms del maestro.
    codis = pd.to_numeric(maestro_mun["Codi"], errors="coerce")
    noms_per_codi = pd.Series(maestro_mun["Municipi"].astype(str).values, index=codis.values)
    noms_per_codi = noms_per_codi[noms_per_codi.index.notna()]
    noms_per_codi.index = noms_per_codi.index.astype(int)
    shp_proj = shapefile_mun.to_crs(epsg=25831)
    shp_proj = shp_proj.assign(nom_maestro=shp_proj["codiine"].map(noms_per_codi))
    shp_proj = shp_proj[shp_proj["nom_maestro"].isin(tracked)]
    centroides = shp_proj.geometry.centroid
    sel_idx = shp_proj.index[shp_proj["nom_maestro"] == selected_mun]
    if len(sel_idx) == 0:
        return [selected_mun]
    centre = centroides.loc[sel_idx[0]]
    dist_km = centroides.distance(centre) / 1000.0
    ordre = dist_km.sort_values().index
    noms = shp_proj.loc[ordre, "nom_maestro"].tolist()
    # el mateix selected_mun ja surt primer (distància 0), però per seguretat es
    # força explícitament i es descarten duplicats de nom si n'hi hagués
    noms = [selected_mun] + [n2 for n2 in noms if n2 != selected_mun]
    return noms[:n]


def _talls_quantils(serie):
    """Talls de color per quantils per al mapa de municipis.

    La distribució dels indicadors municipals és extremadament asimètrica (Barcelona
    s'endú l'extrem: 1 a 1.199 habitatges iniciats el 2025). Amb els trams iguals que
    folium aplica per defecte, gairebé tots els 947 municipis queien al primer tram i
    el mapa sortia tot d'un mateix groc pàl·lid, sense distingir res.

    Retorna None quan no hi ha prou dades o quan els quantils no donen prou talls
    diferents; en aquest cas la crida es queda amb el comportament de sempre."""
    valors = pd.to_numeric(serie, errors="coerce").dropna()
    if len(valors) < 10:
        return None
    talls = sorted({round(float(v), 2) for v in valors.quantile([0, .5, .75, .9, .96, .99, 1])})
    if len(talls) < 3:
        return None
    # Els extrems s'eixamplen (mai s'estrenyen) perquè l'arrodoniment no deixi cap
    # municipi fora de tots els trams, cosa que faria petar folium.
    talls[0] = min(talls[0], float(valors.min()))
    talls[-1] = max(talls[-1], float(valors.max()))
    return talls


def _geojson_mapa(gdf, columnes):
    """GeoJSON que s'envia a un mapa folium: només les columnes que el mapa mostra o
    necessita per pintar, i les coordenades arrodonides a 4 decimals (~10 m, de sobres a
    l'escala d'un mapa de Catalunya; amb els ~15 decimals originals el GeoJSON pesava el
    doble). L'arrodoniment es fa aquí i no a shapefile_mun perquè _municipis_mes_propers
    calcula distàncies amb la geometria original."""
    capa = gdf[columnes + ["geometry"]].copy()
    capa["geometry"] = gpd.GeoSeries(
        shapely.transform(capa.geometry.array, lambda c: np.round(c, 4)), index=capa.index, crs=capa.crs,
    )
    return capa.to_geo_dict()


def _capa_mapa_municipis(_map_df, var_prefix, any, name_var):
    """Capa del mapa de municipis: GeoJSON lleuger (vegeu _geojson_mapa) amb el color de cada
    municipi ja resolt. No es cacheja per separat: només la fa servir html_mapa_municipis,
    que ja guarda el mapa sencer.

    Abans el mapa portava dues capes amb el GeoJSON sencer (un folium.Choropleth per als
    colors i un folium.GeoJson a sobre per al tooltip): ~5 MB de HTML i ~1 s de CPU a cada
    clic. Ara és una sola capa amb el color de cada municipi ja resolt aquí, reproduint
    exactament folium.Choropleth(fill_color="YlOrRd"): mateixos talls (np.histogram sobre
    els de _talls_quantils, o 6 trams iguals), mateixa paleta i mateix criteri
    d'assignació (np.digitize amb l'últim tall inclusiu)."""
    valors = pd.to_numeric(_map_df["valor"], errors="coerce")
    _, talls = np.histogram(valors.dropna().to_numpy(), bins=_talls_quantils(valors) or 6)
    paleta = color_brewer("YlOrRd", n=len(talls) - 1)
    talls_digitize = talls.astype(float)
    talls_digitize[-1] = np.nextafter(talls_digitize[-1], np.inf)
    idx = np.clip(np.digitize(valors.fillna(talls[0]).to_numpy(), talls_digitize) - 1, 0, len(paleta) - 1)
    capa = _map_df[["nom_muni", "valor_fmt", "geometry"]].copy()
    capa["color"] = np.where(valors.isna(), "#d9d9d9", np.array(paleta)[idx])
    capa["opacitat"] = np.where(valors.isna(), 0.25, 0.78)
    return {
        "geojson": _geojson_mapa(capa, ["nom_muni", "valor_fmt", "color", "opacitat"]),
        "llegenda": _files_llegenda(valors, talls, paleta),
    }


def _files_llegenda(valors, talls, paleta):
    """Files (color, text) de la llegenda del mapa, de menys a més. Si totes les dades són enteres (recomptes), els trams no
    es trepitgen («0 – 1», «2 – 25»); si no, cada tram acaba on comença el següent. Els trams on no pot caure cap enter no surten."""
    dades = valors.dropna()
    files = []
    if len(dades):
        enters = bool((dades == dades.round()).all())
        text = lambda v: f"{v:,.0f}".replace(",", ".")
        for i, color in enumerate(paleta):
            de, a = float(talls[i]), float(talls[i + 1])
            if enters:   # mateix criteri que els colors: [de, a), amb l'últim tram tancat
                de = np.ceil(de)
                a = np.floor(a) if i == len(paleta) - 1 else np.ceil(a) - 1
                if de > a:
                    continue
            files.append((color, text(de) if text(de) == text(a) else f"{text(de)} – {text(a)}"))
    if valors.isna().any():
        files.append(("#d9d9d9", "Sense dades"))
    return files


class _LlegendaVertical(MacroElement):
    """Llegenda del mapa en llista vertical, com a control de Leaflet a baix a la dreta (no tapa els botons de dalt)."""
    _template = Template("""
        {% macro script(this, kwargs) %}
        var {{ this.get_name() }} = L.control({position: "bottomright"});
        {{ this.get_name() }}.onAdd = function () {
            var caixa = L.DomUtil.create("div", "llegenda-mapa");
            caixa.innerHTML = {{ this.contingut|tojson }};
            return caixa;
        };
        {{ this.get_name() }}.addTo({{ this._parent.get_name() }});
        {% endmacro %}
    """)

    def __init__(self, titol, files, dark_mode):
        super().__init__()
        fons, text = ("#251d16", "#f2e6d8") if dark_mode else ("#ffffff", "#34231A")
        self.estil = (f"<style>.llegenda-mapa {{ background: {fons}; color: {text}; border-radius: 8px; padding: 8px 11px; "
                      "max-width: 170px; box-shadow: 0 1px 6px rgba(0,0,0,0.3); font: 12px/1.5 Arial, sans-serif; } "
                      ".llegenda-mapa b { display: block; margin-bottom: 4px; line-height: 1.3; } "
                      ".llegenda-mapa div { display: flex; align-items: center; gap: 7px; white-space: nowrap; } "
                      ".llegenda-mapa i { flex: 0 0 14px; height: 12px; border-radius: 3px; border: 1px solid rgba(0,0,0,0.2); }</style>")
        self.contingut = f"<b>{html.escape(titol)}</b>" + "".join(f'<div><i style="background:{c}"></i>{t}</div>' for c, t in files)

    def render(self, **kwargs):
        self.get_root().header.add_child(folium.Element(self.estil), name="estil_llegenda_mapa")
        super().render(**kwargs)


def mostra_mapa_folium(html):
    """Mostra un mapa folium ja renderitzat a HTML (el que retornen les funcions html_mapa_*,
    cachejades). Substitueix st_folium, que tornava a renderitzar el mapa sencer a cada
    crida -- i el modificava, de manera que ni l'objecte folium ni el HTML es podien
    cachejar -- per oferir una interacció de tornada cap a Python (clics, zoom...) que
    l'app no fa servir: tots els mapes es cridaven amb returned_objects=[].
    L'àncora permet que main.css estilitzi NOMÉS aquests iframes, i no els altres
    components.html de la pàgina."""
    st.markdown('<div class="mapa-folium-anchor"></div>', unsafe_allow_html=True)
    components.html(html, height=MAPA_ALCADA)


@st.cache_data(show_spinner=False, max_entries=64)
def html_mapa_municipis(_map_df, var_prefix, any, name_var, dark_mode, ambit="Catalunya"):
    """El mapa de municipis (o, amb ambit="Espanya", de províncies) ja renderitzat, un sol cop per
    indicador, any, tema i àmbit, i compartit entre sessions: el segon usuari que el demana el rep
    sense cap càlcul. Mateix criteri de clau que tmp_map, d'on surt _map_df."""
    if ambit == "Espanya":
        _map_df = _canaries_al_costat(_map_df)
    capa = _capa_mapa_municipis(_map_df, var_prefix, any, name_var)
    m = folium_mapa_municipis(capa, any, name_var, dark_mode, ambit)
    if ambit == "Espanya":
        # Requadre discontinu al voltant de Canàries (no és la seva posició real) i vista inicial que ho abasta tot.
        x0, y0, x1, y1 = _map_df[_map_df["codi"].isin(_CANARIES_CODIS)].total_bounds
        folium.Rectangle([[y0 - 0.25, x0 - 0.25], [y1 + 0.25, x1 + 0.25]], color="#8A6A55", weight=1.2, dash_array="6 5",
                         fill=False, interactive=False).add_to(m)
        x0, y0, x1, y1 = _map_df.total_bounds
        m.fit_bounds([[y0 - 0.1, x0 - 0.8], [y1, x1]])   # marge a l'esquerra per als botons de zoom
    return m.get_root().render()


_CANARIES_CODIS = (35, 38)
# Cantonada sud-oest on es col·loquen: a l'oceà, a l'oest de Galícia i Portugal. A dalt del mapa, perquè es vegin sense
# haver de baixar per la pàgina. El factor d'alçada compensa que la projecció del mapa estira més com més al nord.
_CANARIES_DESTI = (-15.2, 41.5)   # (longitud, latitud)
_CANARIES_FACTOR_ALCADA = 0.84    # cos(42,3°) / cos(28,5°)


def _canaries_al_costat(map_df):
    """Còpia del mapa provincial amb Canàries traslladades al costat de la península, perquè es vegi tot sense desplaçar-se."""
    out = map_df.copy()
    es_canaries = out["codi"].isin(_CANARIES_CODIS)
    x0, y0, _, _ = out[es_canaries].total_bounds
    k = _CANARIES_FACTOR_ALCADA
    # x' = x + (destí - x0); y' = destí + (y - y0) * k
    out.loc[es_canaries, "geometry"] = out.loc[es_canaries, "geometry"].affine_transform(
        [1, 0, 0, k, _CANARIES_DESTI[0] - x0, _CANARIES_DESTI[1] - y0 * k])
    return out


# Vista inicial i etiqueta del tooltip de cada àmbit del mapa interactiu.
_MAPA_AMBITS = {
    "Catalunya": {"location": [41.75, 1.65], "zoom": 8, "alies": "Municipi:"},
    "Espanya": {"location": [39.9, -3.5], "zoom": 6, "alies": "Província:"},
}


def folium_mapa_municipis(capa, any, name_var, dark_mode, ambit="Catalunya"):
    cfg = _MAPA_AMBITS[ambit]
    m = folium.Map(
        location=cfg["location"],
        zoom_start=cfg["zoom"],
        tiles=None,
        control_scale=True,
        prefer_canvas=True,
        zoom_snap=0.25,   # permet ajustar la vista inicial sense saltar un nivell sencer de zoom
    )
    folium.TileLayer(TILES_CLAR, attr=TILES_ATRIBUCIO, name="Clar", control=True, show=not dark_mode, max_native_zoom=TILES_ZOOM_NATIU_MAX).add_to(m)
    folium.TileLayer(TILES_FOSC, attr=TILES_ATRIBUCIO, name="Fosc", control=True, show=dark_mode, max_native_zoom=TILES_ZOOM_NATIU_MAX).add_to(m)

    # Una sola capa per als colors i el tooltip (vegeu _capa_mapa_municipis). El contorn és
    # el que es veia abans, el de la capa superior del tooltip.
    folium.GeoJson(
        capa["geojson"],
        # Sense name, folium bateja la capa amb el seu id intern i al control de
        # capes del mapa hi sortia literalment "macro_element_div_2".
        name=name_var,
        tooltip=folium.GeoJsonTooltip(
            fields=["nom_muni", "valor_fmt"],
            aliases=[cfg["alies"], "Valor:"],
            localize=True,
            sticky=False,
        ),
        style_function=lambda x: {
            "fillColor": x["properties"]["color"],
            "fillOpacity": x["properties"]["opacitat"],
            "weight": 0.35,
            "color": "#444444",
        },
        highlight_function=lambda x: {"weight": 2, "color": "#C1571E"},
    ).add_to(m)
    _LlegendaVertical(f"{name_var} {any}", capa["llegenda"], dark_mode).add_to(m)
    # collapsed=True: plegat queda com una icona discreta.
    folium.LayerControl(collapsed=True).add_to(m)
    return m

# Defining years
max_year= CURRENT_YEAR_LIMIT
# L'últim any tancat es detecta a partir de les dades reals (Producció nacional,
# indicador sempre disponible) en comptes de confiar cegament en
# CURRENT_YEAR_LIMIT - 1: si CURRENT_YEAR_LIMIT s'actualitza abans que arribin
# les dades completes del nou any (p. ex. es puja a l'any següent però encara no
# hi ha 12 mesos/4 trimestres tancats), LAST_CLOSED_YEAR segueix sent l'últim any
# que realment té dades completes, evitant que apunti a una taula buida.
_any_referencia = last_closed_year("iniviv_Nacional", DT_terr_y, df_quarterly=DT_terr, df_monthly=DT_monthly)
if _any_referencia is not None:
    LAST_CLOSED_YEAR = min(LAST_CLOSED_YEAR, _any_referencia)
available_years = list(range(2018, max_year + 1))  # inclou l'any en curs (2018..CURRENT_YEAR_LIMIT) com a opció seleccionable, encara que sigui parcial
index_year = LAST_CLOSED_YEAR  # valor de partida: cada pestanya calcula el seu amb year_selector_options

###################################################################### VIABILITAT DE PROMOCIÓ: FUNCIONS ##########################################################################
# Replica la lògica de càlcul de Viabilidad_promocion/APP_Dades.py (codi de
# referència, no es toca). Diferències deliberades respecte l'original:
#  - Sense Google Sheets: tot es calcula en una sola passada dins del mateix
#    rerun (l'estàtic es calcula sense finançament, el dinàmic consumeix
#    aquests totals i retorna els interessos, i llavors es tanca l'estàtic
#    amb el BAI). L'original resolia aquesta circularitat escrivint/llegint
#    de Sheets entre pestanyes.
#  - Les corbes de ponderació trimestral (construcció/vendes/etc.) són
#    totes editables amb un únic st.data_editor, amb valors per defecte
#    raonables, en comptes de venir precarregades d'un Google Sheet extern
#    que aquí no existeix.
#  - Edificabilitat com a inputs simples (superfície construïda, municipi),
#    sense la pestanya de comparació de 3 propostes ni els enllaços a
#    Autodesk Forma.

def _viab_date_to_quarter(date_val):
    d = pd.to_datetime(date_val)
    quarter = (d.month - 1) // 3 + 1
    return f"{d.year}T{quarter}"

def _viab_add_quarters(start_date, num_quarters):
    current_quarter = _viab_date_to_quarter(start_date)
    year, quarter = current_quarter.split("T")
    new_year = int(year) + (int(quarter) + num_quarters - 1) // 4
    new_quarter = (int(quarter) + num_quarters - 1) % 4 + 1
    return f"{new_year}T{new_quarter}"

def _viab_calcula_tir(cashflows):
    """TIR anualitzada (trimestral × 4), igual que calcula_tir() de Viabilidad_promocion."""
    try:
        irr = npf.irr(np.array(cashflows, dtype=float))
        return round(irr * 100 * 4, 2) if pd.notna(irr) else np.nan
    except Exception:
        return np.nan

def _viab_calcula_payback(cashflows_acum):
    """Primer trimestre on el cash flow acumulat és positiu i es manté >=0 en endavant."""
    for i, value in enumerate(cashflows_acum):
        if value > 0 and all(v >= 0 for v in cashflows_acum[i:]):
            return cashflows_acum.index[i]
    return None

def _viab_default_curves(quarters):
    """Corbes de ponderació trimestral per defecte (sumen 1.0 cadascuna),
    editables per l'usuari. quarters: llista de 10 etiquetes ("2026T1"...)."""
    n = len(quarters)
    def _pad(values):
        values = list(values) + [0.0] * (n - len(values))
        return values[:n]
    curves = pd.DataFrame({
        "EVOLUCIÓ DE LA CONSTRUCCIÓ": _pad([0.05, 0.10, 0.20, 0.25, 0.25, 0.15]),
        "EVOLUCIÓ DE LES VENDES": _pad([0.15, 0.15, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.05, 0.05]),
        "SÒL": _pad([1.0]),
        "ADMINISTRACIÓ DE LA PROMOCIÓ": _pad([0.05, 0.10, 0.20, 0.25, 0.25, 0.15]),
        "COMERCIALITZACIÓ DE LA PROMOCIÓ": _pad([0.15, 0.15, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.05, 0.05]),
        "IVA SÒL": _pad([1.0]),
        "IVA VENDES": _pad([0.15, 0.15, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.05, 0.05]),
        "DESPESES DE CONSTITUCIÓ": _pad([0.0, 0.0, 1.0]),
    }, index=quarters).T
    return curves

def _viab_calcul_estatic(mode, superficie_construida, preciom2, costem2, tipo_interes,
                          rentabilidad_pct=None, preu_solar_manual=None, intereses_hipoteca=0.0,
                          recursos_propis_pct=VIAB_RECURSOS_PROPIS_PCT, credit_pct=VIAB_CREDIT_PCT,
                          otros_solar_pct=VIAB_OTROS_SOLAR_PCT, honoraris_pct=VIAB_HONORARIS_PCT,
                          llicencies_pct=VIAB_LLICENCIES_PCT, gastos_legals_pct=VIAB_GASTOS_LEGALS_PCT,
                          altres_edif_pct=VIAB_ALTRES_EDIF_PCT, admin_promocio_pct=VIAB_ADMIN_PROMOCIO_PCT,
                          comercialitzacio_pct=VIAB_COMERCIALITZACIO_PCT,
                          gastos_constitucio_pct=VIAB_GASTOS_CONSTITUCIO_PCT):
    """Càlcul estàtic (comptes de resultats) sense financiació encara resolta
    del tot: retorna els totals de gastos/ingressos/BAII i, si ja es coneixen
    els interessos (segona passada, després del dinàmic), també el BAI.
    mode: "rentabilitat" o "preu_solar" (els dos mètodes de l'original).
    Els *_pct tenen com a valor per defecte les constants VIAB_* (hipòtesis
    fixes originals), però l'usuari els pot sobreescriure des del panell
    "Hipòtesis i percentatges" de la UI."""
    ingresos = preciom2 * superficie_construida
    edificacion1 = costem2 * superficie_construida
    edificacion2 = honoraris_pct * edificacion1
    edificacion3 = llicencies_pct * edificacion1
    edificacion4 = gastos_legals_pct * edificacion1
    edificacion5 = altres_edif_pct * edificacion1
    admin1 = admin_promocio_pct * edificacion1
    admin2 = comercialitzacio_pct * ingresos
    total_edificacion = edificacion1 + edificacion2 + edificacion3 + edificacion4 + edificacion5

    if mode == "rentabilitat":
        solar1 = ((ingresos / (1 + (rentabilidad_pct / 100))) - total_edificacion - admin1 - admin2) / (1 + otros_solar_pct)
    else:
        solar1 = preu_solar_manual
    solar2 = otros_solar_pct * solar1
    total_solar = solar1 + solar2

    total_gastos = total_solar + total_edificacion + admin1 + admin2
    baii = ingresos - total_gastos

    gastos_constitucio = gastos_constitucio_pct * credit_pct * ingresos
    total_financiacio = intereses_hipoteca + gastos_constitucio
    bai = baii - total_financiacio

    return {
        "ingresos": ingresos, "solar1": solar1, "solar2": solar2, "total_solar": total_solar,
        "edificacion1": edificacion1, "edificacion2": edificacion2, "edificacion3": edificacion3,
        "edificacion4": edificacion4, "edificacion5": edificacion5, "total_edificacion": total_edificacion,
        "admin1": admin1, "admin2": admin2, "total_gastos": total_gastos, "baii": baii,
        "gastos_constitucio": gastos_constitucio, "total_financiacio": total_financiacio, "bai": bai,
        "recursos_propis": recursos_propis_pct * ingresos, "credit_concedit": credit_pct * ingresos,
    }

def _viab_calcul_dinamic(estatic, curves, quarters, tipo_interes,
                          iva_solar_pct=VIAB_IVA_SOLAR_PCT, iva_edificacio_pct=VIAB_IVA_EDIFICACIO_PCT,
                          credit_pct=VIAB_CREDIT_PCT):
    """Taula de cash flows trimestrals (10 columnes T0..T9), replicant
    exactament l'ordre de càlcul de l'original (disposició de crèdit des de
    T2, amortització T6-T9). `curves` és un DataFrame (files=conceptes,
    columnes=quarters) amb pesos que sumen 1.0 per fila."""
    tasa_trim = (tipo_interes / 100) / 4
    df = pd.DataFrame(index=[
        "EVOLUCIÓ DE LES VENDES", "IVA VENDES", "SÒL", "EDIFICACIÓ",
        "ADMINISTRACIÓ DE LA PROMOCIÓ", "COMERCIALITZACIÓ DE LA PROMOCIÓ", "IVA SÒL",
        "DESPESES DE CONSTITUCIÓ",
    ], columns=quarters, dtype=float)

    df.loc["EVOLUCIÓ DE LES VENDES"] = curves.loc["EVOLUCIÓ DE LES VENDES"] * estatic["ingresos"]
    df.loc["IVA VENDES"] = curves.loc["IVA VENDES"] * (iva_edificacio_pct * estatic["edificacion1"])
    df.loc["SÒL"] = curves.loc["SÒL"] * estatic["total_solar"]
    df.loc["EDIFICACIÓ"] = curves.loc["EVOLUCIÓ DE LA CONSTRUCCIÓ"] * estatic["total_edificacion"]
    df.loc["ADMINISTRACIÓ DE LA PROMOCIÓ"] = curves.loc["ADMINISTRACIÓ DE LA PROMOCIÓ"] * estatic["admin1"]
    df.loc["COMERCIALITZACIÓ DE LA PROMOCIÓ"] = curves.loc["COMERCIALITZACIÓ DE LA PROMOCIÓ"] * estatic["admin2"]
    df.loc["IVA SÒL"] = curves.loc["IVA SÒL"] * (iva_solar_pct * estatic["solar1"])
    df.loc["DESPESES DE CONSTITUCIÓ"] = curves.loc["DESPESES DE CONSTITUCIÓ"] * estatic["gastos_constitucio"]

    df.loc["CASH FLOW ABANS DE FINANÇAMENT"] = (
        df.loc["EVOLUCIÓ DE LES VENDES"] + df.loc["IVA VENDES"]
        - df.loc["SÒL"] - df.loc["EDIFICACIÓ"] - df.loc["ADMINISTRACIÓ DE LA PROMOCIÓ"]
        - df.loc["COMERCIALITZACIÓ DE LA PROMOCIÓ"] - df.loc["IVA SÒL"]
    )
    df.loc["CASH FLOW ABANS DE FINANÇAMENT ACUM"] = df.loc["CASH FLOW ABANS DE FINANÇAMENT"].cumsum()

    for row in ["CRÈDIT UTILITZAT", "INTERESSOS SOBRE EL SALDO VIU", "SALDO VIU DEL CRÈDIT", "DEVOLUCIONS DEL PRINCIPAL"]:
        df.loc[row] = np.nan

    cols = quarters  # cols[2] = T2, etc. (igual que l'original: la disposició de crèdit comença al 3r trimestre)
    df.loc["CRÈDIT UTILITZAT", cols[2]] = (
        -df.loc["CASH FLOW ABANS DE FINANÇAMENT ACUM", cols[2]] + df.loc["DESPESES DE CONSTITUCIÓ", cols[2]]
        - estatic["recursos_propis"]
    ) / (1 - tasa_trim)
    df.loc["INTERESSOS SOBRE EL SALDO VIU", cols[2]] = tasa_trim * df.loc["CRÈDIT UTILITZAT", cols[2]]
    df.loc["SALDO VIU DEL CRÈDIT", cols[2]] = df.loc["CRÈDIT UTILITZAT", cols[2]]

    for i in [3, 4, 5]:
        df.loc["CRÈDIT UTILITZAT", cols[i]] = (
            -df.loc["CASH FLOW ABANS DE FINANÇAMENT", cols[i]] + df.loc["INTERESSOS SOBRE EL SALDO VIU", cols[i-1]]
        ) / (1 - tasa_trim)
        df.loc["SALDO VIU DEL CRÈDIT", cols[i]] = df.loc["CRÈDIT UTILITZAT", :cols[i]].dropna().sum()
        df.loc["INTERESSOS SOBRE EL SALDO VIU", cols[i]] = tasa_trim * df.loc["CRÈDIT UTILITZAT", cols[i]]

    for i in [6, 7, 8, 9]:
        df.loc["SALDO VIU DEL CRÈDIT", cols[i]] = 0
        df.loc["INTERESSOS SOBRE EL SALDO VIU", cols[i]] = 0

    df.loc["DEVOLUCIONS DEL PRINCIPAL", cols[6]] = credit_pct * df.loc["EVOLUCIÓ DE LES VENDES", :cols[6]].dropna().sum()
    for i in [7, 8]:
        df.loc["DEVOLUCIONS DEL PRINCIPAL", cols[i]] = credit_pct * df.loc["EVOLUCIÓ DE LES VENDES", cols[i]]
    # cols[9] (DEVOLUCIONES) es queda a NaN de moment, igual que a l'original: es
    # completa amb el fillna(0) de sota (l'última quota no es reparteix explícitament).
    for i in [6, 7, 8, 9]:
        df.loc["CRÈDIT UTILITZAT", cols[i]] = df.loc["DEVOLUCIONS DEL PRINCIPAL", cols[i]] - df.loc["SALDO VIU DEL CRÈDIT", cols[i-1]]

    df = df.fillna(0)

    df.loc["CASH FLOW DESPRÉS DE FINANÇAMENT"] = (
        df.loc["CASH FLOW ABANS DE FINANÇAMENT"] + df.loc["CRÈDIT UTILITZAT"]
        - df.loc["DESPESES DE CONSTITUCIÓ"] - df.loc["INTERESSOS SOBRE EL SALDO VIU"] - df.loc["DEVOLUCIONS DEL PRINCIPAL"]
    )
    df.loc["CASH FLOW DESPRÉS DE FINANÇAMENT ACUM"] = df.loc["CASH FLOW DESPRÉS DE FINANÇAMENT"].cumsum()

    total_intereses = df.loc["INTERESSOS SOBRE EL SALDO VIU"].sum()
    return df, total_intereses

def _viab_fmt_num(value, decimals=0):
    """Formata un número en estil espanyol (punt de milers, coma decimal) per mostrar-lo dins d'un input editable."""
    s = f"{value:,.{decimals}f}"
    return s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")

def _viab_parse_num(text, fallback=0.0):
    """Parseja un text en estil espanyol (1.234,5) a float. Si no és vàlid, retorna el valor anterior."""
    cleaned = re.sub(r"[^\d,.-]", "", str(text)).replace(".", "").replace(",", ".")
    try:
        return float(cleaned)
    except (ValueError, TypeError):
        return fallback

def _viab_number_input(label, key, default, min_value=0.0, decimals=0, help=None, placeholder=None):
    """Input numèric amb format espanyol (p.ex. 3.000,00) en lloc del format natiu (3000.00) de
    st.number_input. `default=None` deixa el camp buit (amb `placeholder`) en comptes d'omplir-lo
    amb un valor orientatiu. `key` ha de ser únic per cada context (p.ex. incloure el municipi)
    perquè el camp es reiniciï correctament quan canvia aquest context."""
    val_key = f"{key}__val"
    if val_key not in st.session_state:
        st.session_state[val_key] = float(default) if default is not None else 0.0

    def _on_change():
        parsed = max(min_value, _viab_parse_num(st.session_state[key], st.session_state[val_key]))
        st.session_state[val_key] = parsed
        st.session_state[key] = _viab_fmt_num(parsed, decimals)

    if key not in st.session_state:
        st.session_state[key] = _viab_fmt_num(st.session_state[val_key], decimals) if default is not None else ""

    st.text_input(label, key=key, help=help, on_change=_on_change, placeholder=placeholder)
    return st.session_state[val_key]

_PROV_ES_PREU = "Preu de l'habitatge lliure per m²"
_PROV_ES_PREU_SOL = "Preu mitjà del sòl per m²"
_PROV_ES_PREUS = (_PROV_ES_PREU, _PROV_ES_PREU_SOL)   # en €/m² i sense rànquing per habitant


def _prov_es_valors(serie, any_):
    """Valor de les províncies un any (Series indexada per codi INE; tot NaN si l'any no hi és)."""
    return serie.loc[any_] if any_ in serie.index else pd.Series(np.nan, index=serie.columns)


def _prov_es_variacio(serie, any_):
    """Variació % respecte de l'any anterior (NaN si no hi ha l'any anterior o val 0)."""
    anterior = _prov_es_valors(serie, any_ - 1)
    return (_prov_es_valors(serie, any_) / anterior.where(anterior > 0) - 1) * 100


def _fmt_prov_n(v):
    return "—" if pd.isna(v) else f"{v:,.0f}".replace(",", ".")


def _fmt_prov_var_fletxa(v):
    """Variació amb fletxa (▲ puja, ▼ baixa), sense color."""
    if pd.isna(v):
        return "—"
    fletxa = "▲" if v > 0 else "▼" if v < 0 else "●"
    return f"{fletxa} {abs(v):.1f}".replace(".", ",") + " %"


def _tag_prov(clau, valor, destacat=False):
    """Etiqueta de dues parts (concepte i valor) per sota dels gràfics de la fitxa de província; amb
    destacat=True el valor va ple de color. L'estil és a main.css (.prov-tag)."""
    classe = "prov-tag-v prov-tag-v-pos" if destacat else "prov-tag-v"
    return f'<span class="prov-tag"><span class="prov-tag-k">{clau}</span><span class="{classe}">{valor}</span></span>'


def _fmt_prov_dec(v, decimals=0):
    """Número en format espanyol (milers amb punt, decimals amb coma)."""
    if pd.isna(v):
        return "—"
    return f"{v:,.{decimals}f}".replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def _grafic_rank_es(valors, destacat, titol, decimals=0, totes=False):
    """Rànquing d'una Series indexada per nom: les 10 primeres + el destacat (amb la seva posició si no
    hi és) o, amb totes=True, les 50."""
    valors = valors.dropna().sort_values(ascending=False)
    if valors.empty:
        return None
    pos = valors.rank(ascending=False, method="min")
    mostrades = list(valors.index) if totes else list(valors.index[:10])
    if destacat in valors.index and destacat not in mostrades:
        mostrades.append(destacat)
    etiquetes = [c if pos[c] <= (len(valors) if totes else 10) else f"{c} (posició {int(pos[c])})" for c in mostrades]
    fig = go.Figure(
        data=[go.Bar(
            x=valors[mostrades].to_numpy(), y=etiquetes, orientation="h",
            marker=dict(color=[COLOR_TERRACOTA if c == destacat else COLOR_CONTEXT for c in mostrades]),
            text=[_fmt_prov_dec(v, decimals) for v in valors[mostrades]], textposition="outside", cliponaxis=False,
            hovertemplate=f"%{{y}}: %{{x:,.{decimals}f}}<extra></extra>",
        )],
        layout=_plotly_layout(
            titol, "", tickformat=None, height=(17 * len(mostrades) + 100) if totes else 420,
            margin=dict(l=0, r=60, t=40, b=56), showlegend=False),
    )
    fig.update_yaxes(autorange="reversed", dtick=1, tickfont=dict(size=10 if totes else 11))
    fig.update_xaxes(tickformat=f",.{decimals}f" if decimals else ",d")
    return fig


# Zones d'origen de la població empadronada (pobnac_*): l'espanyola és per nacionalitat; la resta, la població
# estrangera, per zona d'origen (vegeu diccionario_variables.json de la ETL).
_ORIGEN_DEM = [("rue", "Resta de la UE"), ("reur", "Resta d'Europa"), ("afr", "Àfrica"),
               ("amnord", "Amèrica del Nord i Central"), ("amsud", "Amèrica del Sud"), ("asia", "Àsia i Oceania")]


def comarques_disponibles(provincia=None):
    """Les comarques del mestre municipal més el Lluçanès, que té sèries pròpies però cap municipi assignat al mestre (hi són a Osona)."""
    comarques = set(maestro_mun["Comarca"] if provincia is None else maestro_mun.loc[maestro_mun["Província_comarca"] == provincia, "Comarca"])
    if provincia in (None, "Barcelona") and "trvivt_Lluçanès" in DT_terr.columns:
        comarques.add("Lluçanès")
    return sorted(comarques)


def _nom_pob(nom):
    """El Val d'Aran és "Aran" a les sèries de població."""
    return "Aran" if nom == "Val d'Aran" else nom


# Llegenda al peu del gràfic, ancorada a la vora inferior de la figura (no a l'àrea de dibuix): així queda a la
# mateixa alçada en gràfics amb eixos (barres) i sense (donut) col·locats un al costat de l'altre.
_LLEGENDA_PEU_ES = dict(orientation="h", x=0.5, xanchor="center", yref="container", y=0, yanchor="bottom", traceorder="normal")


def _serie_any_dt(col):
    """Sèrie anual (índex = any enter) d'una columna de DT_terr_y; buida si la columna no hi és."""
    if col not in DT_terr_y.columns:
        return pd.Series(dtype=float)
    anys = pd.to_numeric(DT_terr_y["Fecha"], errors="coerce")
    sr = pd.Series(pd.to_numeric(DT_terr_y[col], errors="coerce").to_numpy(), index=anys.to_numpy())
    sr = sr[sr.index.notna()]
    sr.index = sr.index.astype(int)
    return sr


def _dades_demografia(nom):
    """Població anual d'un territori català: total, de nacionalitat espanyola, estrangera (la resta) i per
    zona d'origen. El Val d'Aran és "Aran" a les sèries de població."""
    nom = _nom_pob(nom)
    d = pd.DataFrame({"pob": _serie_any_dt(f"poptott_{nom}"), "esp": _serie_any_dt(f"pobnac_esp_{nom}")})
    for codi, lab in _ORIGEN_DEM:
        d[lab] = _serie_any_dt(f"pobnac_{codi}_{nom}")
    d["estr"] = d["pob"] - d["esp"]
    d["pct_estr"] = d["estr"] / d["pob"].where(d["pob"] > 0) * 100
    d.index.name = "Any"
    return d


def seccio_demografia_territori(geo, any_sel):
    """Demografia d'una província, àmbit o comarca de Catalunya: targetes, taula anual amb Excel i gràfics de
    la població (evolució, creixement, comparació amb Catalunya) i de la població estrangera per zona d'origen."""
    any_sel = int(any_sel)
    d = _dades_demografia(geo)
    cat = _dades_demografia("Catalunya")
    if d["pob"].dropna().empty:
        st.info(f"No hi ha dades de població de «{geo}».")
        return
    st.subheader(f"DEMOGRAFIA: {geo.upper()}")
    st.markdown(f'<div class="any-linia">ANY {any_sel}</div>', unsafe_allow_html=True)

    pob = d["pob"]
    # Primer any amb població per zona d'origen: la secció (targetes, taula i gràfics) comença aquí. El Lluçanès comença el 2024.
    anys0 = max(2015, int(pob.dropna().index.min()))
    pob_y, pob_p, pob_0 = pob.get(any_sel, np.nan), pob.get(any_sel - 1, np.nan), pob.get(anys0, np.nan)
    var_y = (pob_y / pob_p - 1) * 100 if pd.notna(pob_y) and pd.notna(pob_p) and pob_p > 0 else np.nan
    dif_y = pob_y - pob_p if pd.notna(pob_y) and pd.notna(pob_p) else np.nan
    acum = (pob_y / pob_0 - 1) * 100 if pd.notna(pob_y) and pd.notna(pob_0) and pob_0 > 0 else np.nan
    pct_y, pct_p = d["pct_estr"].get(any_sel, np.nan), d["pct_estr"].get(any_sel - 1, np.nan)
    estr_y, estr_p = d["estr"].get(any_sel, np.nan), d["estr"].get(any_sel - 1, np.nan)
    var_estr = (estr_y / estr_p - 1) * 100 if pd.notna(estr_y) and pd.notna(estr_p) and estr_p > 0 else np.nan
    zones = d.loc[any_sel, [lab for _c, lab in _ORIGEN_DEM]] if any_sel in d.index else pd.Series(dtype=float)
    zones = zones.dropna()
    zona_top = zones.idxmax() if not zones.empty and zones.sum() > 0 else None

    def _nd(v, fmt):
        return "No disponible" if pd.isna(v) else fmt.format(v)

    with targetes_agrupades(PANELLS["demografia"]):
        c1, c2, c3 = st.columns((1, 1, 1))
        with c1:
            st_metric(label="**Població**", value=_nd(pob_y, "{:,.0f}"), delta=None if pd.isna(var_y) else f"{var_y:.1f}%")
        with c2:
            st_metric(label="**Creixement anual (persones)**", value=_nd(dif_y, "{:+,.0f}"), delta=None if pd.isna(var_y) else f"{var_y:.1f}%")
        with c3:
            st_metric(label=f"**Creixement acumulat des del {anys0}**", value=_nd(acum, "{:+.1f}%"))
        c1, c2, c3 = st.columns((1, 1, 1))
        with c1:
            st_metric(label="**Població estrangera (% del total)**", value=_nd(pct_y, "{:.1f}%"), help="Població empadronada de nacionalitat no espanyola.",
                      delta=None if pd.isna(pct_y) or pd.isna(pct_p) else f"{pct_y - pct_p:+.1f} p.p.")
        with c2:
            st_metric(label="**Població estrangera**", value=_nd(estr_y, "{:,.0f}"), delta=None if pd.isna(var_estr) else f"{var_estr:.1f}%",
                      help="Població empadronada de nacionalitat no espanyola.")
        with c3:
            st_metric(label="**Principal zona d'origen estrangera**",
                      value={"Amèrica del Nord i Central": "Amèrica N. i Central"}.get(zona_top, zona_top) or "No disponible",
                      delta=None if zona_top is None else f"{100 * zones[zona_top] / zones.sum():.1f}% de l'estrangera")

    # ---- Taula anual (a pantalla des del 2014; a l'Excel, tota la sèrie) ----------------------------
    taula = pd.DataFrame({
        "Població total": pob,
        "Creixement anual (persones)": pob.diff(),
        "Creixement anual (%)": (pob.pct_change(fill_method=None) * 100).round(1) + 0.0,
        "Població de nacionalitat espanyola": d["esp"],
        "Població estrangera": d["estr"],
        "Població estrangera (% del total)": d["pct_estr"],
        **{f"Estrangera: {lab}": d[lab] for _c, lab in _ORIGEN_DEM},
    }).loc[:any_sel].T
    taula.columns = [str(c) for c in taula.columns]
    files_pct = ("Creixement anual (%)", "Població estrangera (% del total)")
    visible = taula[[c for c in taula.columns if int(c) >= anys0]]
    estil = (visible.style.format(thousands=".", decimal=",", precision=0, na_rep="—")
             .format(thousands=".", decimal=",", precision=1, na_rep="—", subset=pd.IndexSlice[list(files_pct), :]))
    st.markdown("")
    st.markdown("")
    mostra_bloc_taules([
        taula_bloc(lambda: estil.to_html(), taula, f"Demografia_{_norm_nom_prov(geo)}.xlsx", files_un_decimal=files_pct),
    ])

    # ---- Gràfics --------------------------------------------------------------------------------
    pob_df = pd.DataFrame({"Població": pob}).loc[anys0:any_sel]
    base100 = pd.DataFrame({geo: pob / pob.get(anys0) * 100, "Catalunya": cat["pob"] / cat["pob"].get(anys0) * 100}).loc[anys0:any_sel]
    creix = pd.DataFrame({"Creixement anual": pob.diff()}).loc[anys0:any_sel]
    pct_df = pd.DataFrame({geo: d["pct_estr"], "Catalunya": cat["pct_estr"]}).loc[anys0:any_sel].dropna(how="all")
    left, right = st.columns((1, 1))
    with left:
        st_plotly_chart(bar_plotly(pob_df, ["Població"], f"Evolució de la població · {geo}", "Habitants", anys0, any_sel), use_container_width=True, responsive=True)
        st_plotly_chart(bar_plotly(creix, ["Creixement anual"], f"Creixement anual de la població · {geo}", "Persones", anys0, any_sel), use_container_width=True, responsive=True)
    with right:
        st_plotly_chart(line_plotly(base100, [geo, "Catalunya"], f"Evolució de la població (base 100 = {anys0})", "Índex", "Any"), use_container_width=True, responsive=True)
        if not pct_df.empty:
            fig_pct = line_plotly(pct_df, [geo, "Catalunya"], "Població estrangera (% del total)", "%", "Any")
            fig_pct.update_yaxes(tickformat=".1f")
            st_plotly_chart(fig_pct, use_container_width=True, responsive=True)

    # Població estrangera per zona d'origen: composició al llarg dels anys i l'any triat.
    zones_df = d[[lab for _c, lab in _ORIGEN_DEM]].loc[anys0:any_sel].dropna(how="all")
    if not zones_df.empty:
        color_zona = dict(zip(zones_df.columns, colors_series(zones_df.columns)))
        left, right = st.columns((1, 1))
        with left:
            quota = zones_df.div(zones_df.sum(axis=1).where(zones_df.sum(axis=1) > 0), axis=0) * 100
            fig_z = go.Figure(
                data=[go.Bar(x=quota.index, y=quota[lab], name=lab, marker=dict(color=color_zona[lab]),
                             hovertemplate="%{x}: %{y:.1f} %<extra>" + lab + "</extra>")
                      for lab in quota.columns],
                layout=_plotly_layout(f"Població estrangera per zona d'origen (%) · {geo}", "% de la població estrangera",
                                      title_x="Any", tickformat=".0f", barmode="stack",
                                      legend=_LLEGENDA_PEU_ES, margin=dict(l=0, r=10, t=40, b=130), height=470))
            fig_z.update_yaxes(range=[0, 100], ticksuffix=" %")
            st_plotly_chart(fig_z, use_container_width=True, responsive=True)
        with right:
            if not zones.empty and zones.sum() > 0:
                fig_d = go.Figure(
                    data=[go.Pie(labels=list(zones.index), values=zones.to_numpy(), hole=0.5, sort=False,
                                 marker=dict(colors=[color_zona[z] for z in zones.index]))],
                    layout=_plotly_layout(f"Població estrangera per zona d'origen · {any_sel}", "", tickformat=None,
                                          legend=_LLEGENDA_PEU_ES, margin=dict(l=0, r=10, t=40, b=130), height=470))
                st_plotly_chart(fig_d, use_container_width=True, responsive=True)


def _ajusta_evolucio_es(fig, height=420):
    """Gràfic d'evolució d'una fila de tres columnes: mateixa alçada i marges que els rànquings (àrees de
    dibuix alineades), sense títols d'eix (l'indicador ja és al títol de la fila) i amb la llegenda sota."""
    multi = len(fig.data) > 1
    fig.update_layout(height=height, margin=dict(l=0, r=10, t=40, b=56), showlegend=multi,
                      legend=dict(orientation="h", x=0, y=-0.13))
    fig.update_xaxes(title=None)
    fig.update_yaxes(title=None)
    return fig


def seccio_provincies_espanya(any_sel, nom_fx):
    """Espanya > Províncies: els indicadors d'una província (la que es tria a dalt) amb la mateixa
    estructura que la resta de pestanyes -- targetes (3x2), taula anual -- i, a sota, una fila per
    indicador amb tres gràfics: l'evolució de la província i el rànquing entre les 50 províncies en valor
    absolut i per 1.000 habitants. Hi ha vuit sèries provincials (PROV_ES_INDICADORS). El mapa de totes
    les províncies és al Mapa interactiu."""
    any_sel = int(any_sel)
    noms = shapefile_prov.set_index("codi")["nom"]
    codi_fx = int(noms.index[noms == nom_fx][0])
    labels = list(PROV_ES_INDICADORS.keys())
    series = {lab: serie_prov_es(DT_terr_y, pre, lab) for lab, (pre, _font) in PROV_ES_INDICADORS.items()}
    # Població (INE, estimació contínua) i llars (INE, Enquesta Contínua de Llars; de 2014 en endavant)
    series["Població"] = serie_prov_es(DT_terr_y, "poptott_ecp_", "Població")
    series["Llars"] = serie_prov_es(DT_terr_y, "hogares_", "Llars")
    nacional = DT_terr_y.assign(_any=pd.to_numeric(DT_terr_y["Fecha"], errors="coerce")).dropna(subset=["_any"])
    preu_esp, preu_sol_esp = (pd.Series(pd.to_numeric(nacional[col], errors="coerce").to_numpy(),
                                        index=nacional["_any"].astype(int)).replace(0, np.nan)
                              for col in ("prvivlfom_Nacional", "prsolfom_Nacional"))

    st.subheader(f"INDICADORS DE LA PROVÍNCIA: {nom_fx.upper()}")
    st.markdown(f'<div class="any-linia">ANY {any_sel}</div>', unsafe_allow_html=True)

    # ---- Targetes (de dues en dues): valor de l'any i variació (la posició és als rànquings de sota) ----
    with targetes_agrupades(PANELLS["provincia_es"]):
        for i in range(0, len(labels), 2):
            for col_ui, lab in zip(st.columns((1, 1)), labels[i:i + 2]):
                with col_ui:
                    v_totes = _prov_es_valors(series[lab], any_sel)
                    v = v_totes.get(codi_fx, np.nan)
                    var = _prov_es_variacio(series[lab], any_sel).get(codi_fx, np.nan)
                    es_preu = lab in _PROV_ES_PREUS
                    st_metric(label=f"**{lab}**", value="No disponible" if pd.isna(v) else f"{v:,.0f}{' €/m²' if es_preu else ''}",
                              delta=None if pd.isna(var) else f"{var:.1f}%")

    # ---- Dades anuals de la província -----------------------------------------------------------
    fx = pd.DataFrame({lab: series[lab][codi_fx] for lab in labels + ["Població", "Llars"]}).loc[:any_sel]
    fx.index.name = "Any"
    taula_fx = fx.T.rename(index={lab: f"{lab} (€/m²)" for lab in _PROV_ES_PREUS})
    taula_fx.columns = [str(c) for c in taula_fx.columns]
    st.markdown("")
    st.markdown("")
    mostra_bloc_taules([
        taula_bloc(lambda: format_dataframes(taula_fx[[c for c in taula_fx.columns if int(c) >= min(2014, any_sel - 5)]], True).to_html(), taula_fx, f"Provincia_{_norm_nom_prov(nom_fx)}_Espanya_anual.xlsx"),
    ])

    # ---- Evolució i comparativa per indicador: una fila per indicador, tres columnes -----------------
    cv = fx[["Compravendes d'obra nova", "Compravendes de segona mà", "Compravendes totals"]].copy()
    cv.columns = ["Obra nova", "Segona mà", "Total"]
    preu = pd.DataFrame({nom_fx: fx[_PROV_ES_PREU], "Espanya": preu_esp.reindex(fx.index)})
    anys_fx = int(fx.index.min())
    pob = series["Població"]
    pob_any = _prov_es_valors(pob, any_sel)

    st.markdown("")
    st.markdown("")
    st.subheader("EVOLUCIÓ I COMPARATIVA PER INDICADOR")
    # Un indicador per pestanya (abans, sis files seguides amb divuit gràfics); només es calcula la triada. Amb
    # GRAFICS_EN_PESTANYES = False hi tornen a ser totes les files, una sota l'altra.
    _indicadors = ["Habitatges iniciats", "Qualificacions HPO", "Compravendes", "Preus", "Sòl", "Població", "Llars"]
    # Streamlit oblida un widget que no es pinta: així el «Rànquing de» de compravendes es recorda en canviar de pestanya.
    if "espanya_prov_cv_tipus" in st.session_state:
        st.session_state["espanya_prov_cv_tipus"] = st.session_state["espanya_prov_cv_tipus"]
    if GRAFICS_EN_PESTANYES:
        st.markdown('<div class="sel-centrat-anchor grafics-pestanyes-anchor"></div>', unsafe_allow_html=True)
        triats = [st.radio("Gràfics", _indicadors, horizontal=True, key="graf_pestanyes_espanya_provincies", label_visibility="collapsed")]
    else:
        triats = _indicadors
    # Botons com els de la resta de l'app (el radio ja s'estilitza així): 10 primeres o les 50.
    st.markdown('<div class="sel-centrat-anchor"></div>', unsafe_allow_html=True)
    totes = st.radio("**Rànquings:**", ("Top 10", "Totes les províncies"), horizontal=True, key="espanya_prov_rank_n") == "Totes les províncies"
    quants = "50 províncies" if totes else "Top 10"

    def _per_mil(lab):
        """Valor de cada província per 1.000 habitants (població del mateix any), indexat pel nom."""
        v = _prov_es_valors(series[lab], any_sel)
        return (v / pob_any.where(pob_any > 0) * 1000).rename(index=noms)

    # La població de la província només importa als rànquings per 1.000 habitants: va com a etiqueta d'aquests.
    pob_fx = pob_any.get(codi_fx, np.nan)
    etiqueta_pob = _tag_prov("Població", _fmt_prov_n(pob_fx)) if pd.notna(pob_fx) else ""

    def _rank(valors, titol, decimals=0, etiqueta_extra=""):
        """Gràfic de rànquing amb la posició de la província a sota."""
        fig_r = _grafic_rank_es(valors, nom_fx, titol, decimals=decimals, totes=totes)
        if fig_r is None:
            st.info(f"Encara no hi ha dades publicades per al {any_sel}.")
            return
        st_plotly_chart(fig_r, use_container_width=True, responsive=True)
        pos_r = valors.rank(ascending=False, method="min").get(nom_fx)
        if pd.notna(pos_r):
            posicio = _tag_prov("Posició", f"{int(pos_r)} de {int(valors.notna().sum())}", True)
            st.markdown(f'<div class="prov-etiquetes">{posicio}{etiqueta_extra}</div>', unsafe_allow_html=True)

    def _decimals_mil(valors):
        # Els valors petits (p. ex. 0,4 qualificacions d'HPO per 1.000 habitants) necessiten un decimal més.
        return 2 if valors.max() < 10 else 1

    def _cap_fila(titol_fila, primera=False):
        if not (primera or GRAFICS_EN_PESTANYES):
            st.markdown('<hr class="prov-sep">', unsafe_allow_html=True)
        st.markdown(f'<h4 class="prov-fila-titol">{titol_fila}</h4>', unsafe_allow_html=True)

    def _evolucio(grafic_evolucio, lab_valor, prefix_chip=""):
        """Gràfic d'evolució de la província i, a sota, el valor de l'any i la variació."""
        st_plotly_chart(_ajusta_evolucio_es(grafic_evolucio, 340 if totes else 420), use_container_width=True, responsive=True)
        v_fx = _prov_es_valors(series[lab_valor], any_sel).get(codi_fx, np.nan)
        var_fx = _prov_es_variacio(series[lab_valor], any_sel).get(codi_fx, np.nan)
        if pd.notna(v_fx):
            chips = _tag_prov(f"{prefix_chip}{any_sel}", f"{_fmt_prov_n(v_fx)}{' €/m²' if lab_valor in _PROV_ES_PREUS else ''}", True)
            if pd.notna(var_fx):
                chips += _tag_prov(f"vs {any_sel - 1}", _fmt_prov_var_fletxa(var_fx))
            st.markdown(f'<div class="prov-etiquetes">{chips}</div>', unsafe_allow_html=True)

    def _cos_fila(lab_valor, grafic_evolucio, valors_abs, valors_mil, titol_tercer=None, valors_tercer=None, decimals_tercer=1, prefix_chip=""):
        """Evolució de la província, rànquing en valor absolut i rànquing per 1.000 habitants (o el tercer
        rànquing que es passi, p. ex. la variació anual del preu). Amb 10 províncies els tres gràfics van en
        tres columnes; amb les 50, els rànquings són molt alts i l'evolució va a part, a tot l'ample, perquè
        no quedi un buit al costat."""
        if totes:
            _evolucio(grafic_evolucio, lab_valor, prefix_chip)
            c2, c3 = st.columns((1, 1))
        else:
            c1, c2, c3 = st.columns((1, 1, 1))
            with c1:
                _evolucio(grafic_evolucio, lab_valor, prefix_chip)
        with c2:
            _rank(valors_abs, f"Valor absolut · {quants} ({any_sel})")
        with c3:
            if valors_mil is not None:
                _rank(valors_mil, f"Per 1.000 habitants · {quants} ({any_sel})", _decimals_mil(valors_mil), etiqueta_pob)
            else:
                _rank(valors_tercer, f"{titol_tercer} · {quants} ({any_sel})", decimals_tercer)

    for i, (pestanya, lab) in enumerate((("Habitatges iniciats", "Habitatges iniciats"), ("Qualificacions HPO", "Qualificacions provisionals d'HPO"))):
        if pestanya not in triats:
            continue
        _cap_fila(lab, primera=(i == 0))
        _cos_fila(lab, bar_plotly(fx, [lab], f"Evolució · {nom_fx}", "", anys_fx, any_sel),
                  _prov_es_valors(series[lab], any_sel).rename(index=noms), _per_mil(lab))

    if "Compravendes" in triats:
        _cap_fila("Compravendes d'habitatge")
        st.markdown('<div class="sel-centrat-anchor"></div>', unsafe_allow_html=True)
        tipus_cv = st.radio("**Rànquing de:**", ("Totals", "Obra nova", "Segona mà"), horizontal=True, key="espanya_prov_cv_tipus")
        lab_cv = {"Totals": "Compravendes totals", "Obra nova": "Compravendes d'obra nova", "Segona mà": "Compravendes de segona mà"}[tipus_cv]
        _cos_fila("Compravendes totals", stacked_bar_plotly(cv, ["Obra nova", "Segona mà"], f"Evolució · {nom_fx}", "", anys_fx, any_sel),
                  _prov_es_valors(series[lab_cv], any_sel).rename(index=noms), _per_mil(lab_cv), prefix_chip="Total ")

    # El preu no es mesura per habitant: la tercera columna és la variació anual.
    if "Preus" in triats:
        _cap_fila("Preu de l'habitatge lliure per m²")
        _cos_fila(_PROV_ES_PREU, line_plotly(preu, [nom_fx, "Espanya"], f"Evolució (€/m²) · {nom_fx}", "", "Any", replace_0=True),
                  _prov_es_valors(series[_PROV_ES_PREU], any_sel).rename(index=noms), None,
                  "Variació anual (%)", _prov_es_variacio(series[_PROV_ES_PREU], any_sel).rename(index=noms), 1)

    # Sòl: les transaccions, com els altres recomptes; el preu, com el de l'habitatge (variació anual en lloc de per habitant).
    if "Sòl" in triats:
        lab_tr = "Transaccions de sòl"
        _cap_fila(lab_tr)
        _cos_fila(lab_tr, bar_plotly(fx, [lab_tr], f"Evolució · {nom_fx}", "", anys_fx, any_sel),
                  _prov_es_valors(series[lab_tr], any_sel).rename(index=noms), _per_mil(lab_tr))
        _cap_fila(_PROV_ES_PREU_SOL)
        preu_sol = pd.DataFrame({nom_fx: fx[_PROV_ES_PREU_SOL], "Espanya": preu_sol_esp.reindex(fx.index)})
        _cos_fila(_PROV_ES_PREU_SOL, line_plotly(preu_sol, [nom_fx, "Espanya"], f"Evolució del preu del sòl (€/m²) · {nom_fx}", "", "Any", replace_0=True),
                  _prov_es_valors(series[_PROV_ES_PREU_SOL], any_sel).rename(index=noms), None,
                  "Variació anual (%)", _prov_es_variacio(series[_PROV_ES_PREU_SOL], any_sel).rename(index=noms), 1)

    # Població: evolució, rànquing de població i de creixement anual.
    if "Població" in triats:
        _cap_fila("Població")
        _cos_fila("Població", bar_plotly(fx, ["Població"], f"Evolució · {nom_fx}", "", anys_fx, any_sel),
                  _prov_es_valors(series["Població"], any_sel).rename(index=noms), None,
                  "Creixement anual (%)", _prov_es_variacio(series["Població"], any_sel).rename(index=noms), 2)

    # Llars i habitatges iniciats: les llars de l'ECH són una estimació amb molt de soroll d'un any a l'altre,
    # així que la relació es calcula amb tres anys (habitatges iniciats dels 3 anys / increment de llars).
    if "Llars" in triats:
        _cap_fila("Llars i habitatges iniciats")
        llars_s, ini_s = series["Llars"], series["Habitatges iniciats"]
        if fx["Llars"].notna().any():
            if (any_sel - 3) in llars_s.index and any_sel in llars_s.index:
                den = llars_s.loc[any_sel] - llars_s.loc[any_sel - 3]
                bloc = ini_s.loc[any_sel - 2:any_sel]
                # Amb les llars gairebé estancades la relació es dispara (94 el 2020 a Saragossa, amb 56 llars més).
                prou_creixement = den >= 0.01 * llars_s.loc[any_sel - 3]
                ini_per_llar = (bloc.sum().where(bloc.count() == 3) / den.where(prou_creixement)).rename(index=noms)
            else:
                ini_per_llar = pd.Series(dtype=float)
            _cos_fila("Llars", bar_plotly(fx, ["Llars"], f"Llars · {nom_fx}", "", int(fx["Llars"].first_valid_index()), any_sel),
                      _prov_es_valors(llars_s, any_sel).rename(index=noms), None,
                      "Habitatges iniciats per nova llar (3 anys)", ini_per_llar, 2)
            st.caption("Habitatges iniciats per nova llar: habitatges iniciats en els 3 últims anys dividits per l'increment de llars en el mateix període (només si el nombre de llars ha crescut almenys un 1 %).")
        else:
            st.info("Les llars només estan disponibles a partir del 2014.")


def seccio_sol_espanya(any_sel):
    """Espanya > Sector residencial > Sòl: transaccions, valor i superfície del sòl (total, per tipus de comprador i, les
    transaccions, per mida del municipi) i preu mitjà (total i per mida del municipi). Sèries trimestrals i anuals del MIVAU."""
    min_year = 2008

    def _taules(series):
        crus, noms = [c for c, _ in series], [n for _, n in series]
        trimestral = tidy_Catalunya(DT_terr, ["Fecha"] + crus, f"{min_year}-01-01", f"{max_year}-12-31", ["Data"] + noms)
        anual = tidy_Catalunya_anual(DT_terr_y, ["Fecha"] + crus, min_year, annual_upper_bound(crus[0]), ["Any"] + noms)
        return trimestral, anual

    moviment = []
    for pre, nom, curt in _SOL_OPERACIONS:
        moviment.append((f"{pre}fom_Nacional", nom))
        moviment += [(f"{pre}{c}fom_Nacional", f"{curt}: {t.lower()}") for c, t in _SOL_COMPRADORS]
    per_mida = [f"Transaccions: {llarg}" for _, llarg, _ in _SOL_MIDES]
    moviment += [(f"trsol{m}fom_Nacional", nom) for (m, _, _), nom in zip(_SOL_MIDES, per_mida)]
    preu_per_mida = [f"Preu: {llarg}" for _, llarg, _ in _SOL_MIDES]
    preus = [("prsolfom_Nacional", _SOL_PREU)] + [(f"prsol{m}fom_Nacional", nom) for (m, _, _), nom in zip(_SOL_MIDES, preu_per_mida)]
    q, y = _taules(moviment)
    qp, yp = _taules(preus)

    st.subheader("SÒL A ESPANYA")
    st.markdown(f'<div class="any-linia">ANY {any_sel}</div>', unsafe_allow_html=True)
    with targetes_agrupades(PANELLS["sol"]):
        # Primer cada total i després les seves parts (les transaccions per mida del municipi només van a les taules i als gràfics).
        for anual, trimestral, columnes in ((y, q, [c for c in q.columns if c not in per_mida]), (yp, qp, list(qp.columns))):
            for col in columnes:
                st_metric(label=col, value=f"""{indicator_year(anual, trimestral, str(any_sel), col, "level"):,.0f}""",
                          delta=f"""{indicator_year(anual, trimestral, str(any_sel), col, "var")}%""")

    st.markdown("")
    st.markdown("")
    mostra_bloc_taules([
        taula_bloc(lambda: table_trim(q, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(q, 2008), "Sòl_Espanya.xlsx"),
        taula_bloc(lambda: table_year(y, 2014).to_html(), table_year(y, 2008), "Sòl_Espanya_anual.xlsx"),
    ])
    st.subheader("PREU MITJÀ DEL SÒL (€/M\u00b2)")
    st.markdown(f'<div class="any-linia">ANY {any_sel}</div>', unsafe_allow_html=True)
    mostra_bloc_taules([
        taula_bloc(lambda: table_trim(qp, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(qp, 2008), "Preu sòl_Espanya.xlsx"),
        taula_bloc(lambda: table_year(yp, 2014).to_html(), table_year(yp, 2008), "Preu sòl_Espanya_anual.xlsx"),
    ])

    # Als gràfics les sèries porten el nom curt: el títol ja diu de què són.
    def _curt(taula, columnes, noms):
        return taula[columnes].set_axis(noms, axis=1), list(noms)

    compradors = [t for _, t in _SOL_COMPRADORS]
    trams = [curt for _, _, curt in _SOL_MIDES]

    def _per_comprador(taula, operacio, total=False):
        _, nom, curt = operacio
        columnes = ([nom] if total else []) + [f"{curt}: {c.lower()}" for c in compradors]
        return _curt(taula, columnes, (["Total"] if total else []) + compradors)

    def _grafic(funcio, taula_noms, *args, **kwargs):
        return lambda: st_plotly_chart(funcio(taula_noms[0], taula_noms[1], *args, **kwargs), use_container_width=True, responsive=True)

    tr, valor, superficie = _SOL_OPERACIONS
    grafics_en_pestanyes("sol_espanya", [
        ("Transaccions",
         _grafic(line_plotly, _per_comprador(q, tr, total=True), "Evolució trimestral de les transaccions de sòl", "Nombre de transaccions"),
         _grafic(stacked_bar_plotly, _per_comprador(y, tr), "Evolució anual de les transaccions de sòl per tipus de comprador", "Nombre de transaccions", min_year)),
        ("Preu",
         _grafic(line_plotly, _curt(qp, [_SOL_PREU], ["Preu mitjà del sòl"]), "Evolució trimestral del preu mitjà del sòl", "€/m\u00b2"),
         _grafic(bar_plotly, _curt(yp, [_SOL_PREU], ["Preu mitjà del sòl"]), "Evolució anual del preu mitjà del sòl", "€/m\u00b2", min_year)),
        ("Valor i superfície",
         _grafic(stacked_bar_plotly, _per_comprador(y, valor), "Evolució anual del valor de les transaccions de sòl per tipus de comprador", "Milers €", min_year),
         _grafic(stacked_bar_plotly, _per_comprador(y, superficie), "Evolució anual de la superfície de sòl transmesa per tipus de comprador", "Milers m\u00b2", min_year)),
        ("Mida del municipi",
         _grafic(stacked_bar_plotly, _curt(y, per_mida, trams), "Evolució anual de les transaccions de sòl per mida del municipi", "Nombre de transaccions", min_year),
         _grafic(line_plotly, _curt(yp, preu_per_mida, trams), "Evolució anual del preu mitjà del sòl per mida del municipi", "€/m\u00b2", "Any")),
    ])


###################################################################### SCRIPT PESTAÑAS ##########################################################################
if selected == "Espanya":
    # Barra única: territori (tota Espanya o una província), indicador i any. Per província només hi ha la fitxa completa
    # (totes les dades són del sector residencial), així que no es tria indicador.
    barra_esp, fila_esp = barra_seleccio()
    with fila_esp:
        _noms_prov = sorted(shapefile_prov["nom"], key=_norm_nom_prov)
        _terr_esp = selectbox_amb_memoria("Territori", ["Espanya"] + _noms_prov, "espanya_territori", "Espanya", cerca=True, label_visibility="collapsed")
        if _terr_esp == "Espanya":
            selected_type, selected_index = tria_indicador("espanya", _NAV_ESPANYA)
        else:
            selected_type = selected_index = "Províncies"
            selected_prov_nom = _terr_esp
            st.markdown('<div class="nav-fix">Fitxa completa de la província</div>', unsafe_allow_html=True)
    # L'any va a la mateixa fila que l'indicador (a Províncies, al costat del desplegable de província).
    with fila_esp:
        if selected_type=="Províncies":
            # Només anys tancats (com al mapa interactiu): els totals d'un any en curs no es poden
            # comparar entre províncies, i la variació necessita l'any anterior complet (de 2009 en endavant).
            available_years, index_year = year_selector_options("iniviv_Nacional", df_quarterly=DT_terr, df_monthly=DT_monthly, df_annual=DT_terr_y, start_year=2009, nomes_tancats=True)
            selected_year_n = selector_any("espanya_prov_any", available_years, available_years.index(index_year), etiqueta=False)
        else:
            # Cada indicador d'aquesta pestanya té la seva pròpia freqüència de
            # publicació (IPC/Euríbor/Hipoteques solen tenir dada abans que
            # Producció/Compravendes/Preus): el selector d'any usa la columna
            # real de l'indicador seleccionat, no sempre "iniviv_Nacional".
            _ref_col_espanya = {
                "Producció": "iniviv_Nacional",
                "Compravendes": "trvivnes",
                "Preus": "prvivlfom_Nacional",
                "Sòl": "trsolfom_Nacional",
                "Índex de Preus al Consum (IPC)": "IPC_Nacional_x",
                "Consum de ciment": "cons_ciment_Espanya",
                "Tipus d'interès": "Euribor_3m",
                "Mercat hipotecari": "hipon_Nacional",
            }.get(selected_index, "iniviv_Nacional")
            available_years, index_year = year_selector_options(_ref_col_espanya, df_quarterly=DT_terr, df_monthly=DT_monthly, df_annual=DT_terr_y,
                                                                     start_year=2008 if selected_index == "Compravendes" else 2018)
            selected_year_n = selector_any("espanya_any", available_years, available_years.index(index_year), etiqueta=False)
    tanca_panell_indicador(barra_esp)

    if selected_type=="Indicadors econòmics":
        if selected_index=="Índex de Preus al Consum (IPC)":
            st.subheader("ÍNDEX DE PREUS AL CONSUM (IPC)")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            min_year=2002
            # L'IRAV (Índex de Referència d'Actualització de Rendes) només existeix a
            # la font mensual i des del novembre del 2024, així que no entra ni a la
            # taula anual ni al seu Excel: allà s'hi quedarien els tres indicadors
            # que sí que tenen sèrie anual.
            table_espanya_m = tidy_Catalunya_mensual(DT_monthly, ["Fecha", "IPC_Nacional_x", "IPC_subyacente", "IGC_Nacional", "IRAV_Nacional"], f"{str(min_year)}-01-01", date_max_ipc,["Data","IPC (Base 2025)","IPC subjacent", "IGC", "IRAV"])

            table_espanya_m["Inflació"] = table_espanya_m["IPC (Base 2025)"].pct_change(12, fill_method=None).mul(100)
            table_espanya_m["Inflació subjacent"] = table_espanya_m["IPC subjacent"]
            table_espanya_m["Índex de Garantia de Competitivitat (IGC)"] = table_espanya_m["IGC"]
            table_espanya_m["Índex de Referència d'Actualització de Rendes (IRAV)"] = table_espanya_m["IRAV"]
            table_espanya_m = table_espanya_m.drop(["IPC subjacent", "IGC", "IRAV"], axis=1)
            table_espanya_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha","IPC_Nacional_x", "IPC_subyacente", "IGC_Nacional"], min_year, annual_upper_bound("IPC_Nacional_x"),["Any", "IPC (Base 2025)","IPC subjacent", "IGC"])
            table_espanya_y["Inflació"] = table_espanya_y["IPC (Base 2025)"].pct_change(1, fill_method=None).mul(100)
            table_espanya_y["Inflació subjacent"] = table_espanya_y["IPC subjacent"]   # sense arrodonir: la variació es calcula d'aquí
            table_espanya_y["Índex de Garantia de Competitivitat (IGC)"] = table_espanya_y["IGC"]
            table_espanya_y = table_espanya_y.drop(["IPC subjacent", "IGC"], axis=1)

            with targetes_agrupades(PANELLS["ipc"]):
                # També l'any triat que encara no té dada anual (p. ex. el 2026 amb l'any límit ja al 2027).
                _ipc_mensual = selected_year_n==max_year or str(selected_year_n) not in table_espanya_y.index
                if _ipc_mensual:
                    # Quatre targetes en lloc de tres: l'IRAV només s'ensenya en aquesta
                    # branca, que llegeix l'últim valor mensual. A la branca dels anys
                    # anteriors les targetes surten de la taula anual, que no en té.
                    # Cada sèrie s'atura on s'atura: l'IGC arriba fins al juny del 2026 i
                    # l'IPC fins al juliol. Agafar l'última FILA a cebes feia que la
                    # targeta de l'IGC sortís com a "nan%". Es pren l'últim valor
                    # PUBLICAT de cada sèrie, que és el que espera qui ho llegeix.
                    _ipc_any = table_espanya_m[pd.to_datetime(table_espanya_m["Data"]).dt.year==selected_year_n]

                    def _ultim_publicat(col, decimals=1):
                        s = _ipc_any[col].dropna()
                        return f"{round(s.iloc[-1], decimals)}%" if len(s) else "No disponible"

                    def _mes_publicat(col):
                        s = _ipc_any[col].dropna()
                        return _MESOS_CURTS[pd.to_datetime(table_espanya_m.loc[s.index[-1], "Data"]).month - 1] if len(s) else None
                    left, center, right, dreta = st.columns((1,1,1,1))
                    with left:
                        st_metric(label="**Inflació** (var. anual)", value=_ultim_publicat("Inflació"), periode=_mes_publicat("Inflació"))
                    with center:
                        st_metric(label="**Inflació subjacent** (var. anual)", value=_ultim_publicat("Inflació subjacent"), periode=_mes_publicat("Inflació subjacent"))
                    with right:
                        st_metric(label="**Índex de Garantia de Competitivitat** (var. anual)", value=_ultim_publicat("Índex de Garantia de Competitivitat (IGC)"),
                                  periode=_mes_publicat("Índex de Garantia de Competitivitat (IGC)"))
                    with dreta:
                        st_metric(label="**Índex de Referència d'Actualització de Rendes**",
                                  value=_ultim_publicat("Índex de Referència d'Actualització de Rendes (IRAV)", 2),
                                  periode=_mes_publicat("Índex de Referència d'Actualització de Rendes (IRAV)"))
                if not _ipc_mensual:
                    left, center, right= st.columns((1,1,1))
                    with left:
                        st_metric(label="**Inflació** (var. anual mitjana)", value=f"""{round(table_espanya_y[table_espanya_y.index==str(selected_year_n)]["Inflació"].values[0], 1)}%""")
                    with center:
                        st_metric(label="**Inflació subjacent** (var. anual mitjana)", value=f"""{round(table_espanya_y[table_espanya_y.index==str(selected_year_n)]["Inflació subjacent"].values[0], 1)}%""")
                    with right:
                        st_metric(label="**Índex de Garantia de Competitivitat** (var. anual mitjana)", value=f"""{round(table_espanya_y[table_espanya_y.index==str(selected_year_n)]["Índex de Garantia de Competitivitat (IGC)"].values[0], 1)}%""")
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            _mesos_any = table_espanya_m[(table_espanya_m["Data"]>=f"{str(selected_year_n)}-01-01") & (table_espanya_m["Data"]<f"{str(selected_year_n+1)}-01-01")]
            # Als anys anteriors al novembre del 2024 l'IRAV no existeix: en lloc de
            # deixar-hi una fila sencera de guions, es treu la columna d'aquell any.
            _col_irav = "Índex de Referència d'Actualització de Rendes (IRAV)"
            if _col_irav in _mesos_any.columns and _mesos_any[_col_irav].isna().all():
                _mesos_any = _mesos_any.drop(columns=[_col_irav])
            # L'Excel porta NOMÉS l'any triat al desplegable, igual que la taula de
            # pantalla. Abans arrencava en un any fix (2023 aquí i 2024 als tipus
            # d'interès, sense cap motiu) i sortien 32 columnes amb el nom del mes
            # repetit tres vegades -- "Gener" tres cops -- sense dir de quin any era
            # cadascuna, o sigui que el fitxer no es podia fer servir.
            mostra_bloc_taules([
                taula_bloc(lambda: taula_html_es(table_monthly(_mesos_any, selected_year_n)), table_monthly(_mesos_any, selected_year_n), f"{selected_index}_Espanya_{selected_year_n}.xlsx"),
                taula_bloc(lambda: table_year(table_espanya_y, 2008, True, False).to_html(), table_year(table_espanya_y, 2008, True, False), f"{selected_index}_Espanya_anual.xlsx"),
            ])
            st_plotly_chart(line_plotly(table_espanya_m[table_espanya_m.index>="2015-01-01"], ["Inflació", "Inflació subjacent", "Índex de Garantia de Competitivitat (IGC)", "Índex de Referència d'Actualització de Rendes (IRAV)"], "Evolució mensual de la inflació, l'IGC i l'IRAV", "%",  "Any"), use_container_width=True, responsive=True)
        if selected_index=="Consum de ciment":
            st.subheader("CONSUM DE CIMENT")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            min_year=2008
            table_espanya_m = tidy_Catalunya_m(DT_monthly, ["Fecha"] + ["cons_ciment_Espanya"], f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Consum de ciment"])
            table_espanya_q = tidy_Catalunya(DT_terr, ["Fecha","cons_ciment_Espanya"],  f"{str(min_year)}-01-01", f"{date_max_ciment_aux}",["Data", "Consum de ciment"])
            table_espanya_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha","cons_ciment_Espanya"], min_year, annual_upper_bound("cons_ciment_Espanya"),["Any", "Consum de ciment"])
            table_espanya_q = table_espanya_q.dropna(axis=0).div(1000)
            table_espanya_y = table_espanya_y.dropna(axis=0).div(1000)
            # La xifra de l'any en curs surt dels mesos publicats (en milers de tones), igual que la variació.
            table_espanya_milers = table_espanya_m.assign(**{"Consum de ciment": table_espanya_m["Consum de ciment"] / 1000})
            with targetes_agrupades():
                st_metric(label="**Consum de ciment** (Milers de tones)", value=f"""{indicator_year(table_espanya_y, table_espanya_milers, str(selected_year_n), "Consum de ciment", "level", df_aux_alt=table_espanya_q):,.0f}""", delta=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Consum de ciment", "var", "month", df_aux_alt=table_espanya_q)}%""")
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_espanya_q, TAULES_PANTALLA_ANY_INICI, True, False).to_html(), table_trim(table_espanya_q, 2012), f"{selected_index}_Espanya.xlsx"),
                taula_bloc(lambda: table_year(table_espanya_y, 2008, True, False).to_html(), table_year(table_espanya_y, 2008, True, False), f"{selected_index}_Espanya_anual.xlsx"),
            ])
            left, right = st.columns((1,1))
            with left:
                st_plotly_chart(line_plotly(table_espanya_q, ["Consum de ciment"], "Consum de ciment (Milers T.)", "Milers de T."), use_container_width=True, responsive=True)
            with right:
                st_plotly_chart(bar_plotly(table_espanya_y.pct_change(1, fill_method=None).mul(100).dropna(axis=0), ["Consum de ciment"], "Variació anual del consum de ciment (%)", "%", 2012), use_container_width=True, responsive=True)     
        if selected_index=="Tipus d'interès":
            min_year=2008
            st.subheader("TIPUS D'INTERÈS I POLÍTICA MONETÀRIA")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_espanya_m = tidy_Catalunya_mensual(DT_monthly, ["Fecha", "Euribor_1m", "Euribor_3m",	"Euribor_6m", "Euribor_1y", "tipo_hipo"], f"{str(min_year)}-01-01", date_max_euribor,["Data","Euríbor a 1 mes","Euríbor a 3 mesos","Euríbor a 6 mesos","Euríbor a 1 any", "Tipus d'interès d'hipoteques"])
            table_espanya_m = table_espanya_m[["Data","Euríbor a 1 mes","Euríbor a 3 mesos","Euríbor a 6 mesos","Euríbor a 1 any", "Tipus d'interès d'hipoteques"]].reset_index(drop=True).rename(columns={"Data":"Fecha"})
            table_espanya_q = tidy_Catalunya(DT_terr, ["Fecha", "Euribor_1m", "Euribor_3m","Euribor_6m", "Euribor_1y", "tipo_hipo"],  f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Euríbor a 1 mes","Euríbor a 3 mesos","Euríbor a 6 mesos", "Euríbor a 1 any", "Tipus d'interès d'hipoteques"])
            table_espanya_q = table_espanya_q[["Euríbor a 1 mes","Euríbor a 3 mesos","Euríbor a 6 mesos", "Euríbor a 1 any", "Tipus d'interès d'hipoteques"]]
            table_espanya_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha", "Euribor_1m", "Euribor_3m","Euribor_6m", "Euribor_1y", "tipo_hipo"], min_year, annual_upper_bound("Euribor_3m"),["Any", "Euríbor a 1 mes","Euríbor a 3 mesos","Euríbor a 6 mesos", "Euríbor a 1 any", "Tipus d'interès d'hipoteques"])
            table_espanya_y = table_espanya_y[["Euríbor a 1 mes","Euríbor a 3 mesos","Euríbor a 6 mesos","Euríbor a 1 any", "Tipus d'interès d'hipoteques"]]

            with targetes_agrupades(PANELLS["euribor"]):
                if selected_year_n==max_year:
                    left, left_center, right_center, right = st.columns((1,1,1,1))
                    with left:
                        st_metric(label="**Euríbor a 3 mesos** (%)", value=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Euríbor a 3 mesos", "level", df_aux_alt=table_espanya_q, decimals=2):.2f}""", delta=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), ["Euríbor a 3 mesos"], "diff", "month_aux", df_aux_alt=table_espanya_q)} p.b.""")
                    with left_center:
                        st_metric(label="**Euríbor a 6 mesos** (%)", value=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Euríbor a 6 mesos", "level", df_aux_alt=table_espanya_q, decimals=2):.2f}""", delta=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), ["Euríbor a 6 mesos"], "diff", "month_aux", df_aux_alt=table_espanya_q)} p.b.""")
                    with right_center:
                        st_metric(label="**Euríbor a 1 any** (%)", value=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Euríbor a 1 any", "level", df_aux_alt=table_espanya_q, decimals=2):.2f}""", delta=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), ["Euríbor a 1 any"], "diff", "month_aux", df_aux_alt=table_espanya_q)} p.b.""")
                    with right:
                        st_metric(label="**Tipus d'interès d'hipoteques** (%)", value=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Tipus d'interès d'hipoteques", "level", df_aux_alt=table_espanya_q, decimals=2):.2f}""", delta=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), ["Tipus d'interès d'hipoteques"], "diff", "month_aux", df_aux_alt=table_espanya_q)} p.b.""")
                if selected_year_n!=max_year:
                    left, left_center, right_center, right = st.columns((1,1,1,1))
                    with left:
                        st_metric(label="**Euríbor a 3 mesos** (%)", value=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Euríbor a 3 mesos", "level", df_aux_alt=table_espanya_q, decimals=2):.2f}""", delta=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Euríbor a 3 mesos", "diff", "month", df_aux_alt=table_espanya_q)} p.b.""")
                    with left_center:
                        st_metric(label="**Euríbor a 6 mesos** (%)", value=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Euríbor a 6 mesos", "level", df_aux_alt=table_espanya_q, decimals=2):.2f}""", delta=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Euríbor a 6 mesos", "diff", "month", df_aux_alt=table_espanya_q)} p.b.""")
                    with right_center:
                        st_metric(label="**Euríbor a 1 any** (%)", value=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Euríbor a 1 any", "level", df_aux_alt=table_espanya_q, decimals=2):.2f}""", delta=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Euríbor a 1 any", "diff", "month", df_aux_alt=table_espanya_q)} p.b.""")
                    with right:
                        st_metric(label="**Tipus d'interès d'hipoteques** (%)", value=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Tipus d'interès d'hipoteques", "level", df_aux_alt=table_espanya_q, decimals=2):.2f}""", delta=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Tipus d'interès d'hipoteques", "diff", "month", df_aux_alt=table_espanya_q)} p.b.""")
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            _mesos_any = table_espanya_m[(table_espanya_m["Fecha"]>=f"{str(selected_year_n)}-01-01") & (table_espanya_m["Fecha"]<f"{str(selected_year_n+1)}-01-01")]
            # L'Excel porta NOMÉS l'any triat al desplegable, igual que la taula de
            # pantalla. Abans arrencava en un any fix (2023 aquí i 2024 als tipus
            # d'interès, sense cap motiu) i sortien 32 columnes amb el nom del mes
            # repetit tres vegades -- "Gener" tres cops -- sense dir de quin any era
            # cadascuna, o sigui que el fitxer no es podia fer servir.
            mostra_bloc_taules([
                taula_bloc(lambda: taula_html_es(table_monthly(_mesos_any, selected_year_n)), table_monthly(_mesos_any, selected_year_n), f"{selected_index}_Espanya_{selected_year_n}.xlsx"),
                taula_bloc(lambda: table_year(table_espanya_y, 2014, True, False).to_html(), table_year(table_espanya_y, 2014, True, False), f"{selected_index}_Espanya_anual.xlsx"),
            ])
            selected_columns = ["Euríbor a 3 mesos","Euríbor a 6 mesos","Euríbor a 1 any", "Tipus d'interès d'hipoteques"]
            left, right = st.columns((1,1))
            with left:
                st_plotly_chart(line_plotly(table_espanya_m.set_index("Fecha"), selected_columns, "Evolució mensual dels tipus d'interès (%)", "Tipus d'interès (%)",  "Data"), use_container_width=True, responsive=True)
            with right:
                st_plotly_chart(bar_plotly(table_espanya_y, ["Euríbor a 1 any", "Tipus d'interès d'hipoteques"], "Evolució anual dels tipus d'interès (%)", "Tipus d'interès (%)",  2005), use_container_width=True, responsive=True)
        if selected_index=="Mercat hipotecari":
            # Aquesta pàgina és llarga i té tres blocs: pestanyes (només es calcula i es veu el triat).
            st.markdown('<div class="sel-centrat-anchor"></div>', unsafe_allow_html=True)
            apartat_hipo = pestanyes_apartats(["Nombre i import d'hipoteques", "Tipus d'interès", "Tipus de constitució"], "hipo_apartat")
            if apartat_hipo == "Nombre i import d'hipoteques":
                st.subheader("IMPORT I NOMBRE D'HIPOTEQUES INSCRITES EN ELS REGISTRES DE PROPIETAT")
                st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
                min_year=2008
                table_espanya_m = tidy_Catalunya_mensual(DT_monthly, ["Fecha", "hipon_Nacional", "hipoimp_Nacional"], f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data","Nombre d'hipoteques", "Import d'hipoteques"])
                table_espanya_m = table_espanya_m[["Data", "Nombre d'hipoteques", "Import d'hipoteques"]].rename(columns={"Data":"Fecha"})
                table_espanya_q = tidy_Catalunya(DT_terr, ["Fecha", "hipon_Nacional", "hipoimp_Nacional"],  f"{str(min_year)}-01-01", f"{date_max_hipo_aux}",["Data", "Nombre d'hipoteques", "Import d'hipoteques"])
                table_espanya_q = table_espanya_q[["Nombre d'hipoteques", "Import d'hipoteques"]]
                table_espanya_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha","hipon_Nacional", "hipoimp_Nacional"], min_year, annual_upper_bound("hipon_Nacional"),["Any", "Nombre d'hipoteques", "Import d'hipoteques"])
                table_espanya_y = table_espanya_y[["Nombre d'hipoteques", "Import d'hipoteques"]]
                with targetes_agrupades():
                    left, right = st.columns((1,1))
                    with left:
                        st_metric(label="**Nombre d'hipoteques**", value=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Nombre d'hipoteques", "level", df_aux_alt=table_espanya_q):,.0f}""", delta=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Nombre d'hipoteques", "var", "month_aux", df_aux_alt=table_espanya_q)}%""")
                    with right:
                        st_metric(label="**Import d'hipoteques** (Milers d'euros)", value=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Import d'hipoteques", "level", df_aux_alt=table_espanya_q):,.0f}""", delta=f"""{indicator_year(table_espanya_y, table_espanya_m, str(selected_year_n), "Import d'hipoteques", "var", "month_aux", df_aux_alt=table_espanya_q)}%""")

                selected_columns = ["Nombre d'hipoteques", "Import d'hipoteques"]
                st.markdown("")
                st.markdown("")
                # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
                mostra_bloc_taules([
                    taula_bloc(lambda: table_trim(table_espanya_q, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_espanya_q, 2008), f"{selected_index}_Espanya.xlsx"),
                    taula_bloc(lambda: table_year(table_espanya_y, 2009, rounded=False).to_html(), table_year(table_espanya_y, 2008, rounded=False), f"{selected_index}_Espanya_anual.xlsx"),
                ])
                left, right = st.columns((1,1))
                with left:
                    st_plotly_chart(line_plotly(table_espanya_m, ["Nombre d'hipoteques"], "Evolució mensual del nombre d'hipoteques", "Nombre d'hipoteques",  "Data"), use_container_width=True, responsive=True)
                    st_plotly_chart(line_plotly(table_espanya_m, ["Import d'hipoteques"], "Evolució mensual de l'import d'hipoteques (Milers €)", "Import d'hipoteques",  "Data"), use_container_width=True, responsive=True)
                with right:
                    st_plotly_chart(bar_plotly(table_espanya_y, ["Nombre d'hipoteques"], "Evolució anual del nombre d'hipoteques", "Nombre d'hipoteques",  2005), use_container_width=True, responsive=True)
                    st_plotly_chart(bar_plotly(table_espanya_y, ["Import d'hipoteques"], "Evolució anual de l'import d'hipoteques (Milers €)", "Import d'hipoteques",  2005), use_container_width=True, responsive=True)

            # ==== Tipus d'interès i tipus de constitució de les hipoteques (INE) ====
            # Bloc propi, just sota el del nombre d'hipoteques i amb el mateix selector d'any,
            # però amb targetes, taules, Excel i gràfics apart. Només Espanya: l'INE no
            # publica aquestes sèries per a Catalunya. Vegeu _revisio_calculs/PLA_HIPOTEQUES_TIPUS_I_IGC.md.
            # No és el "Tipus d'interès d'hipoteques" del Banco de España de la pestanya Tipus
            # d'interès: són dues fonts diferents i aquí la font va sempre indicada.
            _ine_any_ini = 2009
            _hipo_tipus_cols = ["tipototal_ine", "tipofijo_ine", "tipovariable_ine"]
            _hipo_tipus_noms = ["Tipus d'interès total", "Tipus d'interès fix", "Tipus d'interès variable"]
            _hipo_prop_cols = ["tipofijoprop_ine", "tipovariableprop_ine"]
            _hipo_prop_noms = ["Proporció d'hipoteques a tipus fix", "Proporció d'hipoteques a tipus variable"]

            def _taules_hipo_ine(cols, noms):
                # Mateixes tres formes de taula que la resta de l'app: mensual, trimestral i anual
                # (l'anual només arriba fins a l'últim any que la font ha publicat sencer).
                _m = tidy_Catalunya_mensual(DT_monthly, ["Fecha"] + cols, f"{_ine_any_ini}-01-01", date_max_hipo_aux, ["Data"] + noms)
                _m = _m[["Data"] + noms].reset_index(drop=True).rename(columns={"Data": "Fecha"})
                _q = tidy_Catalunya(DT_terr, ["Fecha"] + cols, f"{_ine_any_ini}-01-01", date_max_hipo_aux, ["Data"] + noms)[noms]
                _y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"] + cols, _ine_any_ini, annual_upper_bound(cols[0]), ["Any"] + noms)[noms]
                return _m, _q, _y

            def _valor_hipo(x, decimals, suffix=""):
                return "No disponible" if pd.isna(x) else f"{x:.{decimals}f}{suffix}"

            def _targeta_hipo_ine(etiqueta, nom, m, q, y, decimals, punts):
                # Nivell de l'any (any obert: mitjana dels mesos publicats) i variació PUNT A PUNT
                # (últim mes publicat contra el mateix mes de l'any anterior; any tancat: desembre
                # contra desembre), en p.b. als tipus i en p.p. a les proporcions.
                try:
                    nivell = indicator_year(y, m, str(selected_year_n), nom, "level", df_aux_alt=q)
                    diff = indicator_year(y, m, str(selected_year_n), nom, "diff", "month", df_aux_alt=q)
                except (IndexError, KeyError):
                    st_metric(label=etiqueta, value="No disponible")
                    return
                if punts:
                    delta = f"{diff} p.b."
                else:
                    delta = f"{round(diff / 100, 1)} p.p."
                st_metric(label=etiqueta, value=_valor_hipo(nivell, decimals, "" if punts else "%"), delta=delta)

            def _taula_anual_hipo(y):
                t = y.reset_index()
                return t[t["Any"] >= str(_ine_any_ini)].set_index("Any").T

            if apartat_hipo == "Tipus d'interès":
                st.subheader("TIPUS D'INTERÈS DE LES HIPOTEQUES SOBRE HABITATGES (INE)")
                _tm, _tq, _ty = _taules_hipo_ine(_hipo_tipus_cols, _hipo_tipus_noms)
                with targetes_agrupades(PANELLS["hipo_tipus"]):
                    _c1, _c2, _c3 = st.columns((1, 1, 1))
                    for _col_ui, _nom in zip((_c1, _c2, _c3), _hipo_tipus_noms):
                        with _col_ui:
                            _targeta_hipo_ine(f"**{_nom}** (%)", _nom, _tm, _tq, _ty, 2, True)
                _mesos_tipus = _tm[(_tm["Fecha"] >= f"{selected_year_n}-01-01") & (_tm["Fecha"] < f"{selected_year_n + 1}-01-01")]
                if _mesos_tipus.empty:
                    st.info(f"L'INE no publica el tipus d'interès de les hipoteques de l'any {selected_year_n}.")
                _taules_tipus = []
                if not _mesos_tipus.empty:
                    _t_mensual = table_monthly(_mesos_tipus, selected_year_n, rounded=False)
                    _taules_tipus.append(taula_bloc(lambda: taula_html_es(_t_mensual, precision=2), _t_mensual, f"Tipus_interes_hipoteques_INE_Espanya_{selected_year_n}.xlsx", "0.00"))
                st.markdown("")
                _taules_tipus.append(taula_bloc(lambda: taula_html_es(_taula_anual_hipo(_ty), precision=2), _taula_anual_hipo(_ty), "Tipus_interes_hipoteques_INE_Espanya_anual.xlsx", "0.00"))
                mostra_bloc_taules(_taules_tipus)
                left, right = st.columns((1, 1))
                with left:
                    _fig = line_plotly(_tm.set_index("Fecha"), _hipo_tipus_noms, "Evolució mensual dels tipus d'interès de les hipoteques (%)", "Tipus d'interès (%)", "Data")
                    _fig.update_yaxes(tickformat=".1f")
                    st_plotly_chart(_fig, use_container_width=True, responsive=True)
                with right:
                    _fig = bar_plotly(_ty, _hipo_tipus_noms, "Evolució anual dels tipus d'interès de les hipoteques (%)", "Tipus d'interès (%)", _ine_any_ini)
                    _fig.update_yaxes(tickformat=".1f")
                    st_plotly_chart(_fig, use_container_width=True, responsive=True)

            if apartat_hipo == "Tipus de constitució":
                st.subheader("TIPUS DE CONSTITUCIÓ DE LES HIPOTEQUES: PROPORCIÓ DEL NOMBRE D'HIPOTEQUES (INE)")
                _pm, _pq, _py = _taules_hipo_ine(_hipo_prop_cols, _hipo_prop_noms)
                with targetes_agrupades():
                    _c1, _c2 = st.columns((1, 1))
                    for _col_ui, _nom in zip((_c1, _c2), _hipo_prop_noms):
                        with _col_ui:
                            _targeta_hipo_ine(f"**{_nom}**", _nom, _pm, _pq, _py, 1, False)
                _mesos_prop = _pm[(_pm["Fecha"] >= f"{selected_year_n}-01-01") & (_pm["Fecha"] < f"{selected_year_n + 1}-01-01")]
                if _mesos_prop.empty:
                    st.info(f"L'INE no publica la proporció d'hipoteques per tipus de constitució de l'any {selected_year_n}.")
                _taules_prop = []
                if not _mesos_prop.empty:
                    _p_mensual = table_monthly(_mesos_prop, selected_year_n, rounded=False)
                    _taules_prop.append(taula_bloc(lambda: taula_html_es(_p_mensual, precision=1), _p_mensual, f"Proporcio_hipoteques_tipus_constitucio_INE_Espanya_{selected_year_n}.xlsx", "0.0"))
                st.markdown("")
                _taules_prop.append(taula_bloc(lambda: taula_html_es(_taula_anual_hipo(_py), precision=1), _taula_anual_hipo(_py), "Proporcio_hipoteques_tipus_constitucio_INE_Espanya_anual.xlsx", "0.0"))
                mostra_bloc_taules(_taules_prop)
                left, right = st.columns((1, 1))
                with left:
                    st_plotly_chart(stacked_bar_mensual_plotly(_pm.set_index("Fecha"), _hipo_prop_noms, "Proporció mensual del nombre d'hipoteques per tipus de constitució (%)", "%"), use_container_width=True, responsive=True)
                with right:
                    _fig = stacked_bar_plotly(_py, _hipo_prop_noms, "Proporció anual del nombre d'hipoteques per tipus de constitució (%)", "%", _ine_any_ini)
                    _fig.update_yaxes(range=[0, 100], tickformat=".0f")
                    st_plotly_chart(_fig, use_container_width=True, responsive=True)

    if selected_type=="Sector residencial":
        if selected_index=="Producció":
            min_year=2008
            st.subheader("PRODUCCIÓ D'HABITATGES A ESPANYA")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_esp_m = tidy_Catalunya_m(DT_monthly, ["Fecha"] + concatenate_lists(["iniviv_","finviv_"], "Nacional"), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Habitatges iniciats", "Habitatges acabats"])                                                                                                                                                                                                                                                                                                                     
            table_esp = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["iniviv_","finviv_"], "Nacional") + concatenate_lists(["calprov_", "calprovpub_", "calprovpriv_", "caldef_", "caldefpub_", "caldefpriv_"], "Espanya"), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Habitatges iniciats", "Habitatges acabats", 
                                                                                                                                                                                                                                                                                            "Qualificacions provisionals d'HPO", "Qualificacions provisionals d'HPO (Promotor públic)", "Qualificacions provisionals d'HPO (Promotor privat)", 
                                                                                                                                                                                                                                                                                            "Qualificacions definitives d'HPO",  "Qualificacions definitives d'HPO (Promotor públic)", "Qualificacions definitives d'HPO (Promotor privat)"])
            table_esp_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"] + concatenate_lists(["iniviv_","finviv_"], "Nacional")+ concatenate_lists(["calprov_", "calprovpub_", "calprovpriv_", "caldef_", "caldefpub_", "caldefpriv_"], "Espanya"), min_year, annual_upper_bound("iniviv_Nacional"),["Any", "Habitatges iniciats", "Habitatges acabats", "Qualificacions provisionals d'HPO", "Qualificacions provisionals d'HPO (Promotor públic)", "Qualificacions provisionals d'HPO (Promotor privat)", "Qualificacions definitives d'HPO",  "Qualificacions definitives d'HPO (Promotor públic)", "Qualificacions definitives d'HPO (Promotor privat)"])
            with targetes_agrupades():
                left, right = st.columns((1,1))
                with left:
                    st_metric(label="**Habitatges iniciats**", value=f"""{indicator_year(table_esp_y, table_esp_m, str(selected_year_n), "Habitatges iniciats", "level", df_aux_alt=table_esp):,.0f}""", delta=f"""{indicator_year(table_esp_y, table_esp_m, str(selected_year_n), "Habitatges iniciats", "var", "month", df_aux_alt=table_esp)}%""")
                with right:
                    st_metric(label="**Habitatges acabats**", value=f"""{indicator_year(table_esp_y, table_esp_m, str(selected_year_n), "Habitatges acabats", "level", df_aux_alt=table_esp):,.0f}""", delta=f"""{indicator_year(table_esp_y, table_esp_m, str(selected_year_n), "Habitatges acabats", "var", "month", df_aux_alt=table_esp)}%""")

                left, right = st.columns((1,1))    
                with left:
                    try:
                        st_metric(label="**Qualificacions provisionals d'HPO**", value=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Qualificacions provisionals d'HPO", "level"):,.0f}""", delta=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Qualificacions provisionals d'HPO", "var")}%""")
                    except IndexError:
                        st_metric(label="**Qualificacions provisionals d'HPO**", value="No disponible")
                with right:
                    try:
                        st_metric(label="**Qualificacions definitives d'HPO**", value=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Qualificacions definitives d'HPO", "level"):,.0f}""", delta=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Qualificacions definitives d'HPO", "var")}%""")
                    except IndexError:
                        st_metric(label="**Qualificacions definitives d'HPO**", value="No disponible")

                left, right = st.columns((1,1))
                with left:
                    try:
                        st_metric(label="**Qualificacions provisionals d'HPO** (Promotor públic)", value=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Qualificacions provisionals d'HPO (Promotor públic)", "level"):,.0f}""", delta=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Qualificacions provisionals d'HPO (Promotor públic)", "var")}%""")
                    except IndexError:
                        st_metric(label="**Qualificacions provisionals d'HPO** (Promotor públic)", value="No disponible")

                with right:
                    try:
                        st_metric(label="**Qualificacions provisionals d'HPO** (Promotor privat)", value=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Qualificacions provisionals d'HPO (Promotor privat)", "level"):,.0f}""", delta=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Qualificacions provisionals d'HPO (Promotor privat)", "var")}%""")
                    except IndexError:
                        st_metric(label="**Qualificacions provisionals d'HPO** (Promotor privat)", value="No disponible")
                left, right = st.columns((1,1))
                with left:
                    try:
                        st_metric(label="**Qualificacions definitives d'HPO** (Promotor públic)", value=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Qualificacions definitives d'HPO (Promotor públic)", "level"):,.0f}""", delta=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Qualificacions definitives d'HPO (Promotor públic)", "var")}%""")
                    except IndexError:
                        st_metric(label="**Qualificacions definitives d'HPO** (Promotor públic)", value="No disponible")
                with right:
                    try:
                        st_metric(label="**Qualificacions definitives d'HPO** (Promotor privat)", value=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Qualificacions definitives d'HPO (Promotor privat)", "level"):,.0f}""", delta=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Qualificacions definitives d'HPO (Promotor privat)", "var")}%""")
                    except IndexError:
                        st_metric(label="**Qualificacions definitives d'HPO** (Promotor privat)", value="No disponible")

            selected_columns_aux = ["Habitatges iniciats", "Habitatges acabats"]
            selected_columns_aux1 = ["Qualificacions provisionals d'HPO (Promotor públic)", "Qualificacions provisionals d'HPO (Promotor privat)"]
            selected_columns_aux2 = ["Qualificacions definitives d'HPO (Promotor públic)", "Qualificacions definitives d'HPO (Promotor privat)"]
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_esp, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_esp, 2008), f"{selected_index}_Espanya.xlsx"),
                taula_bloc(lambda: table_year(table_esp_y, 2014).to_html(), table_year(table_esp_y, 2008), f"{selected_index}_Espanya_anual.xlsx"),
            ])
            grafics_en_pestanyes("prod_espanya", [
                ("Evolució", lambda: st_plotly_chart(line_plotly(table_esp, selected_columns_aux, "Evolució trimestral de la producció d'habitatges", "Nombre d'habitatges"), use_container_width=True, responsive=True), lambda: st_plotly_chart(bar_plotly(table_esp_y, selected_columns_aux, "Evolució anual de la producció d'habitatges", "Nombre d'habitatges", 2005), use_container_width=True, responsive=True)),
                ("Qualificacions HPO", lambda: st_plotly_chart(stacked_bar_plotly(table_esp_y, selected_columns_aux1, "Qualificacions provisionals de protecció oficial segons tipus de promotor", "Nombre d'habitatges", 2014), use_container_width=True, responsive=True), lambda: st_plotly_chart(stacked_bar_plotly(table_esp_y, selected_columns_aux2, "Qualificacions definitives de protecció oficial segons tipus de promotor", "Nombre d'habitatges", 2014), use_container_width=True, responsive=True)),
            ])
        if selected_index=="Compravendes":
            min_year=2008
            st.subheader("COMPRAVENDES D'HABITATGES A ESPANYA")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_esp_m = tidy_Catalunya_m(DT_monthly, ["Fecha"] + ["trvivses", "trvivnes"], f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"])
            table_esp_m["Compravendes d'habitatge total"] = table_esp_m["Compravendes d'habitatge de segona mà"] + table_esp_m["Compravendes d'habitatge nou"]
            table_esp = tidy_Catalunya(DT_terr, ["Fecha", "trvivses", "trvivnes"], f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data","Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"])
            table_esp["Compravendes d'habitatge total"] = table_esp["Compravendes d'habitatge de segona mà"] + table_esp["Compravendes d'habitatge nou"]
            table_esp = table_esp[["Compravendes d'habitatge total","Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"]]
            table_esp_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha", "trvivses", "trvivnes"], min_year, annual_upper_bound("trvivnes"),["Any", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"])
            table_esp_y["Compravendes d'habitatge total"] = table_esp_y["Compravendes d'habitatge de segona mà"] + table_esp_y["Compravendes d'habitatge nou"]
            table_esp_y = table_esp_y[["Compravendes d'habitatge total","Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"]]

            with targetes_agrupades():
                left, center, right = st.columns((1,1,1))
                with left:
                    try:
                        st_metric(label="**Compravendes d'habitatge total**", value=f"""{indicator_year(table_esp_y, table_esp_m, str(selected_year_n), "Compravendes d'habitatge total", "level"):,.0f}""", delta=f"""{indicator_year(table_esp_y, table_esp_m, str(selected_year_n), "Compravendes d'habitatge total", "var", "month")}%""")
                    except IndexError:
                        st_metric(label="**Compravendes d'habitatge total**", value="No disponible")
                with center:
                    try:
                        st_metric(label="**Compravendes d'habitatge de segona mà**", value=f"""{indicator_year(table_esp_y, table_esp_m, str(selected_year_n), "Compravendes d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_esp_y, table_esp_m, str(selected_year_n), "Compravendes d'habitatge de segona mà", "var", "month")}%""")
                    except IndexError:
                        st_metric(label="**Compravendes d'habitatge de segona mà**", value="No disponible")
                with right:
                    try:
                        st_metric(label="**Compravendes d'habitatge nou**", value=f"""{indicator_year(table_esp_y, table_esp_m, str(selected_year_n), "Compravendes d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_esp_y, table_esp_m, str(selected_year_n), "Compravendes d'habitatge nou", "var", "month")}%""")
                    except IndexError:
                        st_metric(label="**Compravendes d'habitatge nou**", value="No disponible")
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_esp, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_esp, 2008), f"{selected_index}_Espanya.xlsx"),
                taula_bloc(lambda: table_year(table_esp_y, 2014).to_html(), table_year(table_esp_y, 2008), f"{selected_index}_Espanya_anual.xlsx"),
            ])
            st.markdown('<div class="sel-centrat-anchor grafics-pestanyes-anchor"></div>', unsafe_allow_html=True)
            apartat = pestanyes_apartats(["Tipologia", "Estrangers", "Nacionalitats", "Històric"], "compravendes_apartat_espanya")
            if apartat == "Tipologia":
                left_col, right_col = st.columns((1,1))
                with left_col:
                    st_plotly_chart(line_plotly(table_esp[table_esp.notna()], table_esp.columns.tolist(), "Evolució trimestral de les compravendes d'habitatge per tipologia d'habitatge", "Nombre de compravendes"), use_container_width=True, responsive=True)
                with right_col:
                    st_plotly_chart(stacked_bar_plotly(table_esp_y[table_esp_y.notna()], table_esp.columns.tolist()[1:3], "Evolució anual de les compravendes d'habitatge per tipologia d'habitatge", "Nombre de compravendes", 2008), use_container_width=True, responsive=True)
            elif apartat == "Estrangers":
                mostra_compravendes_estrangers_registradors(selected_year_n)
            else:
                mostra_nacionalitats_registradors(selected_year_n, historic=apartat == "Històric")
        if selected_index=="Preus":
                min_year=2008
                st.subheader("VALOR TASAT MITJÀ D'HABITATGE LLIURE €/M\u00b2 (MIVAU)")
                st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
                table_esp = tidy_Catalunya(DT_terr, ["Fecha", "prvivlfom_Nacional", "prvivlnfom_Nacional"], f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Preu de l'habitatge lliure", "Preu de l'habitatge lliure nou"])
                table_esp_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha", "prvivlfom_Nacional", "prvivlnfom_Nacional"], min_year, annual_upper_bound("prvivlfom_Nacional"),["Any", "Preu de l'habitatge lliure", "Preu de l'habitatge lliure nou"])
                with targetes_agrupades():
                    left, right = st.columns((1,1))
                    with left:
                        try:
                            st_metric(label=f"""**Preu de l'habitatge lliure** (€/m\u00b2)""", value=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Preu de l'habitatge lliure", "level"):,.0f}""")
                        except IndexError:
                            st_metric(label="**Preu de l'habitatge lliure** (€/m\u00b2)", value="No disponible")
                    with right:
                        try:
                            st_metric(label=f"""**Preu de l'habitatge lliure nou** (€/m\u00b2)""", value=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Preu de l'habitatge lliure nou", "level"):,.0f}""")
                        except IndexError:
                            st_metric(label="**Preu de l'habitatge lliure nou** (€/m\u00b2)", value="No disponible")

                st.markdown("")
                st.markdown("")
                # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
                mostra_bloc_taules([
                    taula_bloc(lambda: table_trim(table_esp, TAULES_PANTALLA_ANY_INICI, True, False).to_html(), table_trim(table_esp, 2008, True, False), f"{selected_index}_Espanya.xlsx"),
                    taula_bloc(lambda: table_year(table_esp_y, 2014, True, False).to_html(), table_year(table_esp_y, 2008, True, False), f"{selected_index}_Espanya_anual.xlsx"),
                ])
                left_col, right_col = st.columns((1,1))
                with left_col:
                    st_plotly_chart(line_plotly(table_esp, table_esp.columns.tolist(), "Preus per m\u00b2 de taxació per tipologia d'habitatge", "€/m\u00b2"), use_container_width=True, responsive=True)
                with right_col:
                    st_plotly_chart(bar_plotly(table_esp_y, table_esp.columns.tolist(), "Preus per m\u00b2 de taxació per tipologia d'habitatge", "€/m\u00b2", 2010), use_container_width=True, responsive=True)
                st.subheader("VARIACIONS ANUALS DE L'ÍNDEX DEL PREU DE L'HABITATGE (INE)")
                st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
                table_esp = tidy_Catalunya(DT_terr, ["Fecha", "ipves", "ipvses", "ipvnes"], f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"])
                table_esp_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha", "ipves", "ipvses", "ipvnes"], min_year, annual_upper_bound("ipves"),["Any", "Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"])
                with targetes_agrupades():
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label=f"""**Preu d'habitatge total** (var. anual)""", value=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Preu d'habitatge total", "level", decimals=2)} %""")
                        except IndexError:
                            st_metric(label="**Preu d'habitatge total** (var. anual)", value="No disponible")
                    with center:
                        try:
                            st_metric(label=f"""**Preu d'habitatge de segona mà** (var. anual)""", value=f"""{indicator_year(table_esp_y, table_esp, str(selected_year_n), "Preu d'habitatge de segona mà", "level", decimals=2)} %""")
                        except IndexError:
                            st_metric(label="**Preu d'habitatge de segona mà** (var. anual)", value="No disponible")
                    with right:
                        try:
                            st_metric(label=f"""**Preu d'habitatge nou** (var. anual)""", value=f"""{round(indicator_year(table_esp_y, table_esp, str(selected_year_n), "Preu d'habitatge nou", "level"),1)} %""")
                        except IndexError:
                            st_metric(label="**Preu d'habitatge nou** (var. anual)", value="No disponible")

                st.markdown("")
                st.markdown("")
                # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
                mostra_bloc_taules([
                    taula_bloc(lambda: table_trim(table_esp, TAULES_PANTALLA_ANY_INICI, True, False, zero_es_dada=True).to_html(), table_trim(table_esp, 2008, True, False, zero_es_dada=True), "Index_preus_INE_Espanya.xlsx"),
                    taula_bloc(lambda: table_year(table_esp_y, 2014, True, False).to_html(), table_year(table_esp_y, 2008, True, False), "Index_preus_INE_Espanya_anual.xlsx"),
                ], variacio=False)   # les files ja són variacions anuals de l'índex
                left_col, right_col = st.columns((1,1))
                with left_col:
                    st_plotly_chart(line_plotly(table_esp, table_esp.columns.tolist(), "Índex trimestral de preus per tipologia d'habitatge (variació anual %)", "%"), use_container_width=True, responsive=True)
                with right_col:
                    st_plotly_chart(bar_plotly(table_esp_y, table_esp.columns.tolist(), "Índex anual de preus per tipologia d'habitatge (variació anual %)", "%", 2007), use_container_width=True, responsive=True)

if selected == "Espanya":
    if selected_type == "Províncies":
        seccio_provincies_espanya(selected_year_n, selected_prov_nom)
    elif selected_type == "Sector residencial" and selected_index == "Sòl":
        seccio_sol_espanya(selected_year_n)
    font_peu = FONTS_INDICADORS["Espanya"].get(selected_index)
    if selected_index == "Compravendes":
        font_peu = font_compravendes(font_peu)
    mostra_font(font_peu)

if selected == "Catalunya":
    barra_cat, fila_cat = barra_seleccio()
    with fila_cat:
        selector_territori("provambit_territori", CAT_PROVINCIES, CAT_AMBITS, _canvi_territori_indicadors)
        selected_type, selected_index = tria_indicador("catalunya", _NAV_CATALUNYA)
        selected_indicator = "Indicadors econòmics" if selected_type == "Indicadors econòmics" else "Sector residencial"
    with fila_cat:
        # Cada indicador d'aquesta pestanya té la seva pròpia freqüència de
        # publicació (Hipoteques/Consum de ciment solen tenir dada abans que
        # Producció/Compravendes): el selector d'any usa la columna real de
        # l'indicador seleccionat, no sempre "iniviv_Catalunya".
        _ref_col_catalunya = {
            "Producció": "iniviv_Catalunya",
            "Compravendes": "trvivt_Catalunya",
            "Preus": "prvivt_Catalunya",
            "Superfície": "supert_Catalunya",
            "Costos de construcció": "Costos_edificimitjaneres",
            "Mercat laboral": "emptot_Catalunya",
            "Consum de Ciment": "cons_ciment_Catalunya",
            "Mercat hipotecari": "hipon_Catalunya",
        }.get(selected_index, "iniviv_Catalunya")
        available_years, index_year = year_selector_options(_ref_col_catalunya, df_quarterly=DT_terr, df_monthly=DT_monthly, df_annual=DT_terr_y)
        selected_year_n = selector_any("catalunya_any", available_years, available_years.index(index_year), etiqueta=False)
    tanca_panell_indicador(barra_cat)

    if selected_indicator=="Indicadors econòmics":
        if selected_index=="Mercat laboral":
            st.subheader("MERCAT LABORAL DEL SECTOR DE LA CONSTRUCCIÓ")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            min_year=2008
            table_catalunya_m = tidy_Catalunya_m(DT_monthly, ["Fecha"] + ["ssunempcons_Catalunya", "aficons_Catalunya"], f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Atur registrat del sector de la construcció", "Afiliats del sector de la construcció"])
            table_catalunya_q = tidy_Catalunya(DT_terr, ["Fecha", "emptot_Catalunya", "empcons_Catalunya", "ssunempcons_Catalunya", "aficons_Catalunya"],  f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Total població ocupada", "Ocupació del sector de la construcció","Atur registrat del sector de la construcció", "Afiliats del sector de la construcció"])
            table_catalunya_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha","emptot_Catalunya", "empcons_Catalunya", "ssunempcons_Catalunya", "aficons_Catalunya"], min_year, annual_upper_bound("emptot_Catalunya"),["Any", "Total població ocupada", "Ocupació del sector de la construcció","Atur registrat del sector de la construcció", "Afiliats del sector de la construcció"])
            table_catalunya_q = table_catalunya_q.dropna(axis=0)
            table_catalunya_y = table_catalunya_y.dropna(axis=0)
            with targetes_agrupades(PANELLS["treball"]):
                left, right = st.columns((1,1))
                with left:
                    st_metric(label="**Total població ocupada** (Milers)", value=f"""{indicator_year(table_catalunya_y, table_catalunya_q, str(selected_year_n), "Total població ocupada", "level"):,.0f}""", delta=f"""{indicator_year(table_catalunya_y, table_catalunya_q, str(selected_year_n), "Total població ocupada", "var")}%""")
                    st_metric(label="**Atur registrat del sector de la construcció**", value=f"""{indicator_year(table_catalunya_y, table_catalunya_m, str(selected_year_n), "Atur registrat del sector de la construcció", "level", df_aux_alt=table_catalunya_q):,.0f}""", delta=f"""{indicator_year(table_catalunya_y, table_catalunya_m, str(selected_year_n), "Atur registrat del sector de la construcció", "var", "month", df_aux_alt=table_catalunya_q)}%""")
                with right:
                    st_metric(label="**Ocupació del sector de la construcció** (Milers)", value=f"""{indicator_year(table_catalunya_y, table_catalunya_q, str(selected_year_n), "Ocupació del sector de la construcció", "level"):,.0f}""", delta=f"""{indicator_year(table_catalunya_y, table_catalunya_q, str(selected_year_n), "Ocupació del sector de la construcció", "var")}%""")
                    st_metric(label="**Afiliats del sector de la construcció**", value=f"""{indicator_year(table_catalunya_y, table_catalunya_m, str(selected_year_n), "Afiliats del sector de la construcció", "level", df_aux_alt=table_catalunya_q):,.0f}""", delta=f"""{indicator_year(table_catalunya_y, table_catalunya_m, str(selected_year_n), "Afiliats del sector de la construcció", "var", "month", df_aux_alt=table_catalunya_q)}%""")
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_catalunya_q, TAULES_PANTALLA_ANY_INICI, rounded=True).to_html(), table_trim(table_catalunya_q, 2012, rounded=True), f"{selected_index}_Catalunya.xlsx"),
                taula_bloc(lambda: table_year(table_catalunya_y, 2014, rounded=True).to_html(), table_year(table_catalunya_y, 2008, rounded=True), f"{selected_index}_Catalunya_anual.xlsx"),
            ])

            
            left, right = st.columns((1,1))
            with left:
                st_plotly_chart(bar_plotly(table_catalunya_y, ["Total població ocupada", "Ocupació del sector de la construcció"], "Ocupats totals i del sector de la construcció (milers)", "Milers de persones", 2014), use_container_width=True, responsive=True)
            with right:
                st_plotly_chart(bar_plotly(table_catalunya_y, ["Afiliats del sector de la construcció", "Atur registrat del sector de la construcció"], "Afiliats i aturats del sector de la construcció", "Persones", 2014), use_container_width=True, responsive=True)

        if selected_index=="Costos de construcció":
            st.subheader("COSTOS DE CONSTRUCCIÓ PER TIPOLOGIA EDIFICATÒRIA")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            min_year=2013
            table_catalunya_q = tidy_Catalunya(DT_terr, ["Fecha", "Costos_edificimitjaneres", "Costos_Unifamiliar2plantes", "Costos_nauind", "Costos_edificioficines"],  f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Edifici renda normal entre mitjaneres", "Unifamiliar de dues plantes entre mitjaneres", "Nau industrial", "Edifici d’oficines entre mitjaneres"])
            table_catalunya_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha","Costos_edificimitjaneres", "Costos_Unifamiliar2plantes", "Costos_nauind", "Costos_edificioficines"], min_year, annual_upper_bound("Costos_edificimitjaneres"),["Any", "Edifici renda normal entre mitjaneres", "Unifamiliar de dues plantes entre mitjaneres", "Nau industrial", "Edifici d’oficines entre mitjaneres"])
            table_catalunya_q = table_catalunya_q.dropna(axis=0)
            table_catalunya_y = table_catalunya_y.dropna(axis=0)
            with targetes_agrupades(PANELLS["costos"]):
                left, right = st.columns((1,1))
                with left:
                    st_metric(label="**Edifici renda normal entre mitjaneres** (€/m\u00b2)", value=f"""{indicator_year(table_catalunya_y, table_catalunya_q, str(selected_year_n), "Edifici renda normal entre mitjaneres", "level"):,.0f}""", delta=f"""{indicator_year(table_catalunya_y, table_catalunya_q, str(selected_year_n), "Edifici renda normal entre mitjaneres", "var")}%""")
                    st_metric(label="**Nau industrial** (€/m\u00b2)", value=f"""{indicator_year(table_catalunya_y, table_catalunya_q, str(selected_year_n), "Nau industrial", "level"):,.0f}""", delta=f"""{indicator_year(table_catalunya_y, table_catalunya_q, str(selected_year_n), "Nau industrial", "var")}%""")
                with right:
                    st_metric(label="**Unifamiliar de dues plantes entre mitjaneres** (€/m\u00b2)", value=f"""{indicator_year(table_catalunya_y, table_catalunya_q, str(selected_year_n), "Unifamiliar de dues plantes entre mitjaneres", "level"):,.0f}""", delta=f"""{indicator_year(table_catalunya_y, table_catalunya_q, str(selected_year_n), "Unifamiliar de dues plantes entre mitjaneres", "var")}%""")
                    st_metric(label="**Edifici d’oficines entre mitjaneres** (€/m\u00b2)", value=f"""{indicator_year(table_catalunya_y, table_catalunya_q, str(selected_year_n), "Edifici d’oficines entre mitjaneres", "level"):,.0f}""", delta=f"""{indicator_year(table_catalunya_y, table_catalunya_q, str(selected_year_n), "Edifici d’oficines entre mitjaneres", "var")}%""")
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_catalunya_q, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_catalunya_q, 2013), f"{selected_index}_Catalunya.xlsx"),
                taula_bloc(lambda: table_year(table_catalunya_y, 2013, rounded=True).to_html(), table_year(table_catalunya_y, 2013, rounded=True), f"{selected_index}_Catalunya_anual.xlsx"),
            ])
            left, right = st.columns((1,1))
            with left:
                st_plotly_chart(line_plotly(table_catalunya_q, ["Edifici renda normal entre mitjaneres", "Unifamiliar de dues plantes entre mitjaneres", "Nau industrial", "Edifici d’oficines entre mitjaneres"], "Costos de construcció per tipologia (€/m\u00b2)", "€/m\u00b2 construït"), use_container_width=True, responsive=True)
            with right:
                st_plotly_chart(line_plotly(table_catalunya_q.pct_change(4, fill_method=None).mul(100).iloc[4:,:], ["Edifici renda normal entre mitjaneres", "Unifamiliar de dues plantes entre mitjaneres", "Nau industrial", "Edifici d’oficines entre mitjaneres"], "Costos de construcció per tipologia (% var. anual)", "%"), use_container_width=True, responsive=True)

        if selected_index=="Consum de Ciment":
            st.subheader("CONSUM DE CIMENT")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            min_year=2012
            table_catalunya_m = tidy_Catalunya_m(DT_monthly, ["Fecha"] + ["cons_ciment_Catalunya"], f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Consum de ciment"])
            table_catalunya_q = tidy_Catalunya(DT_terr, ["Fecha","cons_ciment_Catalunya"],  f"{str(min_year)}-01-01", f"{date_max_ciment_aux}",["Data", "Consum de ciment"])
            table_catalunya_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha","cons_ciment_Catalunya"], min_year, annual_upper_bound("cons_ciment_Catalunya"),["Any", "Consum de ciment"])

            table_catalunya_q = table_catalunya_q.dropna(axis=0).div(1000)
            table_catalunya_y = table_catalunya_y.dropna(axis=0).div(1000)
            # La xifra de l'any en curs surt dels mesos publicats (en milers de tones), igual que la variació.
            table_catalunya_milers = table_catalunya_m.assign(**{"Consum de ciment": table_catalunya_m["Consum de ciment"] / 1000})
            with targetes_agrupades():
                st_metric(label="**Consum de ciment** (Milers de tones)", value=f"""{indicator_year(table_catalunya_y, table_catalunya_milers, str(selected_year_n), "Consum de ciment", "level", df_aux_alt=table_catalunya_q):,.0f}""", delta=f"""{indicator_year(table_catalunya_y, table_catalunya_m, str(selected_year_n), "Consum de ciment", "var", "month", df_aux_alt=table_catalunya_q)}%""")
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_catalunya_q, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_catalunya_q, 2014), "Consum de ciment_Catalunya.xlsx"),
                taula_bloc(lambda: table_year(table_catalunya_y, 2014, True).to_html(), table_year(table_catalunya_y, 2014, True), "Consum de ciment_Catalunya_anual.xlsx"),
            ])
            left, right = st.columns((1,1))
            with left:
                st_plotly_chart(line_plotly(table_catalunya_q, ["Consum de ciment"], "Consum de ciment (Milers T.)", "Milers de T."), use_container_width=True, responsive=True)
            with right:
                st_plotly_chart(bar_plotly(table_catalunya_y.pct_change(1, fill_method=None).mul(100).dropna(axis=0), ["Consum de ciment"], "Variació anual del consum de ciment (%)", "%", 2012), use_container_width=True, responsive=True)
        if selected_index=="Mercat hipotecari":
            st.subheader("IMPORT I NOMBRE D'HIPOTEQUES INSCRITES EN ELS REGISTRES DE PROPIETAT")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            min_year=2008
            table_catalunya_m = tidy_Catalunya_mensual(DT_monthly, ["Fecha", "hipon_Catalunya", "hipoimp_Catalunya"], f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data","Nombre d'hipoteques", "Import d'hipoteques"])
            table_catalunya_m = table_catalunya_m[["Data","Nombre d'hipoteques", "Import d'hipoteques"]].rename(columns={"Data":"Fecha"})
            table_catalunya_q = tidy_Catalunya(DT_terr, ["Fecha", "hipon_Catalunya", "hipoimp_Catalunya"],  f"{str(min_year)}-01-01", f"{date_max_hipo_aux}",["Data", "Nombre d'hipoteques", "Import d'hipoteques"])
            table_catalunya_q = table_catalunya_q[["Nombre d'hipoteques", "Import d'hipoteques"]]
            table_catalunya_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha","hipon_Catalunya", "hipoimp_Catalunya"], min_year, annual_upper_bound("hipon_Catalunya"),["Any", "Nombre d'hipoteques", "Import d'hipoteques"])
            table_catalunya_y = table_catalunya_y[["Nombre d'hipoteques", "Import d'hipoteques"]]
            with targetes_agrupades():
                left, right = st.columns((1,1))
                with left:
                    st_metric(label="**Nombre d'hipoteques**", value=f"""{indicator_year(table_catalunya_y, table_catalunya_m, str(selected_year_n), "Nombre d'hipoteques", "level", df_aux_alt=table_catalunya_q):,.0f}""", delta=f"""{indicator_year(table_catalunya_y, table_catalunya_m, str(selected_year_n), "Nombre d'hipoteques", "var", "month_aux", df_aux_alt=table_catalunya_q)}%""")
                with right:
                    st_metric(label="**Import d'hipoteques** (Milers €)", value=f"""{indicator_year(table_catalunya_y, table_catalunya_m, str(selected_year_n), "Import d'hipoteques", "level", df_aux_alt=table_catalunya_q):,.0f}""", delta=f"""{indicator_year(table_catalunya_y, table_catalunya_m, str(selected_year_n), "Import d'hipoteques", "var", "month_aux", df_aux_alt=table_catalunya_q)}%""")
            selected_columns = ["Nombre d'hipoteques", "Import d'hipoteques"]
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_catalunya_q, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_catalunya_q, 2014), f"{selected_index}_Catalunya.xlsx"),
                taula_bloc(lambda: table_year(table_catalunya_y, 2014, rounded=False).to_html(), table_year(table_catalunya_y, 2014, rounded=False), f"{selected_index}_Catalunya_anual.xlsx"),
            ])

            left, right = st.columns((1,1))
            with left:
                st_plotly_chart(line_plotly(table_catalunya_m, ["Nombre d'hipoteques"], "Evolució mensual del nombre d'hipoteques", "Nombre d'hipoteques",  "Data"), use_container_width=True, responsive=True)
                st_plotly_chart(line_plotly(table_catalunya_m, ["Import d'hipoteques"], "Evolució mensual de l'import d'hipoteques (Milers €)", "Import d'hipoteques",  "Data"), use_container_width=True, responsive=True)
            with right:
                st_plotly_chart(bar_plotly(table_catalunya_y, ["Nombre d'hipoteques"], "Evolució anual del nombre d'hipoteques", "Nombre d'hipoteques",  2005), use_container_width=True, responsive=True)
                st_plotly_chart(bar_plotly(table_catalunya_y, ["Import d'hipoteques"], "Evolució anual de l'import d'hipoteques (Milers €)", "Import d'hipoteques",  2005), use_container_width=True, responsive=True)

    if selected_indicator=="Sector residencial":
        if selected_type=="Venda":
            if selected_index=="Producció":
                min_year=2008
                st.subheader("PRODUCCIÓ D'HABITATGES A CATALUNYA")
                st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
                table_cat_m = tidy_Catalunya_m(DT_monthly, ["Fecha"] + concatenate_lists(["iniviv_","finviv_"], "Catalunya"), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Habitatges iniciats", "Habitatges acabats"])    
                table_Catalunya = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["iniviv_","iniviv_uni_", "iniviv_pluri_","finviv_","finviv_uni_", "finviv_pluri_"], "Catalunya") + concatenate_lists(["calprov_", "calprovpub_", "calprovpriv_", "caldef_", "caldefpub_", "caldefpriv_"], "Cataluña"), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Habitatges iniciats","Habitatges iniciats unifamiliars", "Habitatges iniciats plurifamiliars", "Habitatges acabats", "Habitatges acabats unifamiliars", "Habitatges acabats plurifamiliars",
                                                                                                                                                                                                                                                                                                                                   "Qualificacions provisionals d'HPO", "Qualificacions provisionals d'HPO (Promotor públic)", "Qualificacions provisionals d'HPO (Promotor privat)", 
                                                                                                                                                                                                                                                                                                                                    "Qualificacions definitives d'HPO",  "Qualificacions definitives d'HPO (Promotor públic)", "Qualificacions definitives d'HPO (Promotor privat)"])
                table_Catalunya_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"] + concatenate_lists(["iniviv_","iniviv_uni_", "iniviv_pluri_","finviv_","finviv_uni_", "finviv_pluri_"], "Catalunya") + concatenate_lists(["calprov_", "calprovpub_", "calprovpriv_", "caldef_", "caldefpub_", "caldefpriv_"], "Cataluña"), min_year, annual_upper_bound("iniviv_Catalunya"),["Any","Habitatges iniciats","Habitatges iniciats unifamiliars", "Habitatges iniciats plurifamiliars", "Habitatges acabats", "Habitatges acabats unifamiliars", "Habitatges acabats plurifamiliars",
                                                                                                                                                                                                                                                                                                                                              "Qualificacions provisionals d'HPO", "Qualificacions provisionals d'HPO (Promotor públic)", "Qualificacions provisionals d'HPO (Promotor privat)", 
                                                                                                                                                                                                                                                                                                                                                "Qualificacions definitives d'HPO",  "Qualificacions definitives d'HPO (Promotor públic)", "Qualificacions definitives d'HPO (Promotor privat)"])
                table_Catalunya_pluri = _tidy_produccio_web(DT_terr, ["Fecha"] + concatenate_lists(["iniviv_pluri_50m2_","iniviv_pluri_5175m2_", "iniviv_pluri_76100m2_","iniviv_pluri_101125m2_", "iniviv_pluri_126150m2_", "iniviv_pluri_150m2_"], "Catalunya"), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Plurifamiliar fins a 50m2","Plurifamiliar entre 51m2 i 75 m2", "Plurifamiliar entre 76m2 i 100m2","Plurifamiliar entre 101m2 i 125m2", "Plurifamiliar entre 126m2 i 150m2", "Plurifamiliar de més de 150m2"])
                table_Catalunya_uni = _tidy_produccio_web(DT_terr, ["Fecha"] + concatenate_lists(["iniviv_uni_50m2_","iniviv_uni_5175m2_", "iniviv_uni_76100m2_","iniviv_uni_101125m2_", "iniviv_uni_126150m2_", "iniviv_uni_150m2_"], "Catalunya"), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Unifamiliar fins a 50m2","Unifamiliar entre 51m2 i 75 m2", "Unifamiliar entre 76m2 i 100m2","Unifamiliar entre 101m2 i 125m2", "Unifamiliar entre 126m2 i 150m2", "Unifamiliar de més de 150m2"])
                with targetes_agrupades():
                    left, center, right = st.columns((1,1,1))
                    with left:
                        st_metric(label="**Habitatges iniciats**", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Habitatges iniciats", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Habitatges iniciats", "var")}%""")
                    with center:
                        try:
                            st_metric(label="**Habitatges iniciats plurifamiliars**", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Habitatges iniciats plurifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Habitatges iniciats plurifamiliars", "var")}%""")
                        except IndexError:
                            st_metric(label="**Habitatges iniciats plurifamiliars**", value="No disponible")
                    with right:
                        try:
                            st_metric(label="**Habitatges iniciats unifamiliars**", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Habitatges iniciats unifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Habitatges iniciats unifamiliars", "var")}%""")
                        except IndexError:
                            st_metric(label="**Habitatges iniciats unifamiliars**", value="No disponible")
                    left, center, right = st.columns((1,1,1))
                    with left:
                        st_metric(label="**Habitatges acabats**", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Habitatges acabats", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Habitatges acabats", "var")}%""")
                    with center:
                        try:
                            st_metric(label="**Habitatges acabats plurifamiliars**", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Habitatges acabats plurifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Habitatges acabats plurifamiliars", "var")}%""")
                        except IndexError:
                            st_metric(label="**Habitatges acabats plurifamiliars**", value="No disponible")
                    with right:
                        try:
                            st_metric(label="**Habitatges acabats unifamiliars**", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Habitatges acabats unifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Habitatges acabats unifamiliars", "var")}%""")
                        except IndexError:
                            st_metric(label="**Habitatges acabats unifamiliars**", value="No disponible")
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label="**Qualificacions provisionals d'HPO**", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Qualificacions provisionals d'HPO", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Qualificacions provisionals d'HPO", "var")}%""")
                        except IndexError:
                            st_metric(label="**Qualificacions provisionals d'HPO**", value="No disponible")
                    with center:
                        try:
                            st_metric(label="**Qualificacions provisionals d'HPO** (Promotor públic)", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Qualificacions provisionals d'HPO (Promotor públic)", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Qualificacions provisionals d'HPO (Promotor públic)", "var")}%""")
                        except IndexError:
                            st_metric(label="**Qualificacions provisionals d'HPO** (Promotor públic)", value="No disponible")
                    with right:
                        try:
                            st_metric(label="**Qualificacions provisionals d'HPO** (Promotor privat)", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Qualificacions provisionals d'HPO (Promotor privat)", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Qualificacions provisionals d'HPO (Promotor privat)", "var")}%""")
                        except IndexError:
                            st_metric(label="**Qualificacions provisionals d'HPO** (Promotor privat)", value="No disponible")
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label="**Qualificacions definitives d'HPO**", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Qualificacions definitives d'HPO", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Qualificacions definitives d'HPO", "var")}%""")
                        except IndexError:
                            st_metric(label="**Qualificacions definitives d'HPO**", value="No disponible")
                    with center:
                        try:
                            st_metric(label="**Qualificacions definitives d'HPO** (Promotor públic)", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Qualificacions definitives d'HPO (Promotor públic)", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n),  "Qualificacions definitives d'HPO (Promotor públic)", "var")}%""")
                        except IndexError:
                            st_metric(label="**Qualificacions definitives d'HPO** (Promotor públic)", value="No disponible")
                    with right:
                        try:
                            st_metric(label="**Qualificacions definitives d'HPO** (Promotor privat)", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Qualificacions definitives d'HPO (Promotor privat)", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n),  "Qualificacions definitives d'HPO (Promotor privat)", "var")}%""")
                        except IndexError:
                            st_metric(label="**Qualificacions definitives d'HPO** (Promotor privat)", value="No disponible")
                # st.markdown("La producció d'habitatge a Catalunya al 2022")
                
                # selected_columns = st.multiselect("**Selecció d'indicadors:**", table_Catalunya.columns.tolist(), default=table_Catalunya.columns.tolist())
                selected_columns_ini = [col for col in table_Catalunya.columns.tolist() if col.startswith("Habitatges iniciats ")]
                selected_columns_fin = [col for col in table_Catalunya.columns.tolist() if col.startswith("Habitatges acabats ")]
                selected_columns_aux = ["Habitatges iniciats", "Habitatges acabats"]
                selected_columns_aux1 = ["Qualificacions provisionals d'HPO (Promotor públic)", "Qualificacions provisionals d'HPO (Promotor privat)"]
                selected_columns_aux2 = ["Qualificacions definitives d'HPO (Promotor públic)", "Qualificacions definitives d'HPO (Promotor privat)"]
                st.markdown("")
                st.markdown("")
                # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
                mostra_bloc_taules([
                    taula_bloc(lambda: table_trim(table_Catalunya, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_Catalunya, 2008), f"{selected_index}_Catalunya.xlsx"),
                    taula_bloc(lambda: table_year(table_Catalunya_y, 2014).to_html(), table_year(table_Catalunya_y, 2008), f"{selected_index}_Catalunya_anual.xlsx"),
                ])

                grafics_en_pestanyes("prod_catalunya", [
                    ("Evolució", lambda: st_plotly_chart(line_plotly(table_Catalunya, selected_columns_aux, "Evolució trimestral de la producció d'habitatges", "Nombre d'habitatges"), use_container_width=True, responsive=True), lambda: st_plotly_chart(bar_plotly(table_Catalunya_y, selected_columns_aux, "Evolució anual de la producció d'habitatges", "Nombre d'habitatges", 2005), use_container_width=True, responsive=True)),
                    ("Qualificacions HPO", lambda: st_plotly_chart(stacked_bar_plotly(table_Catalunya_y, selected_columns_aux1, "Qualificacions provisionals de protecció oficial segons tipus de promotor", "Nombre d'habitatges", 2014), use_container_width=True, responsive=True), lambda: st_plotly_chart(stacked_bar_plotly(table_Catalunya_y, selected_columns_aux2, "Qualificacions definitives de protecció oficial segons tipus de promotor", "Nombre d'habitatges", 2014), use_container_width=True, responsive=True)),
                    ("Per tipologia",
                     lambda: _tipologia_web(DT_terr, "Catalunya", table_Catalunya, selected_columns_ini, "iniviv", "2013T1", max_year),
                     lambda: _tipologia_web(DT_terr, "Catalunya", table_Catalunya, selected_columns_fin, "finviv", "2013T1", max_year)),
                    ("Per superfície",
                     lambda: _superficie_web(DT_terr, "Catalunya", table_Catalunya, table_Catalunya_pluri, "pluri", max_year),
                     lambda: _superficie_web(DT_terr, "Catalunya", table_Catalunya, table_Catalunya_uni, "uni", max_year)),
                ])
            if selected_index=="Compravendes":
                min_year=2014
                st.subheader("COMPRAVENDES D'HABITATGES A CATALUNYA")
                st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
                table_Catalunya = tidy_Catalunya(DT_terr, ["Fecha", "trvivt_Catalunya", "trvivs_Catalunya", "trvivn_Catalunya"], f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"])
                table_Catalunya_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha", "trvivt_Catalunya", "trvivs_Catalunya", "trvivn_Catalunya"], min_year, annual_upper_bound("trvivt_Catalunya"),["Any", "Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"])
                with targetes_agrupades():
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label="**Compravendes d'habitatge total**", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Compravendes d'habitatge total", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Compravendes d'habitatge total", "var")}%""")
                        except IndexError:
                            st_metric(label="**Compravendes d'habitatge total**", value="No disponible")
                    with center:
                        try:
                            st_metric(label="**Compravendes d'habitatge de segona mà**", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Compravendes d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Compravendes d'habitatge de segona mà", "var")}%""")
                        except IndexError:
                            st_metric(label="**Compravendes d'habitatge de segona mà**", value="No disponible")
                    with right:
                        try:
                            st_metric(label="**Compravendes d'habitatge nou**", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Compravendes d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Compravendes d'habitatge nou", "var")}%""")
                        except IndexError:
                            st_metric(label="**Compravendes d'habitatge nou**", value="No disponible")
                st.markdown("")
                st.markdown("")
                # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
                mostra_bloc_taules([
                    taula_bloc(lambda: table_trim(table_Catalunya, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_Catalunya, 2014), f"{selected_index}_Catalunya.xlsx"),
                    taula_bloc(lambda: table_year(table_Catalunya_y, 2014).to_html(), table_year(table_Catalunya_y, 2014), f"{selected_index}_Catalunya_anual.xlsx"),
                ])
                st.markdown('<div class="sel-centrat-anchor grafics-pestanyes-anchor"></div>', unsafe_allow_html=True)
                apartat = pestanyes_apartats(["Tipologia", "Característiques"], "compravendes_apartat_catalunya")
                if apartat == "Tipologia":
                    left_col, right_col = st.columns((1,1))
                    with left_col:
                        st_plotly_chart(line_plotly(table_Catalunya,  table_Catalunya.columns.tolist(), "Evolució trimestral de les compravendes d'habitatge per tipologia", "Nombre de compravendes"), use_container_width=True, responsive=True)
                    with right_col:
                        st_plotly_chart(stacked_bar_plotly(table_Catalunya_y,  table_Catalunya.columns.tolist()[1:3], "Evolució anual de les compravendes d'habitatge per tipologia", "Nombre de compravendes", 2014), use_container_width=True, responsive=True)
                else:
                    mostra_compravendes_desglossament("Catalunya", "Catalunya", selected_year_n, "Catalunya")
            if selected_index=="Preus":
                min_year=2014
                st.subheader("PREUS PER M\u00b2 CONSTRUÏT")
                st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
                table_Catalunya = tidy_Catalunya(DT_terr, ["Fecha", "prvivt_Catalunya", "prvivs_Catalunya", "prvivn_Catalunya"], f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"])
                table_Catalunya_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha", "prvivt_Catalunya", "prvivs_Catalunya", "prvivn_Catalunya"], min_year, annual_upper_bound("prvivt_Catalunya"),["Any", "Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"])
                with targetes_agrupades():
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label="**Preu d'habitatge total** (€/m\u00b2)", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Preu d'habitatge total", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Preu d'habitatge total", "var")}%""")
                        except IndexError:
                            st_metric(label="**Preu d'habitatge total** (€/m\u00b2)", value="No disponible")  
                    with center:
                        try:
                            st_metric(label="**Preu d'habitatge de segona mà** (€/m\u00b2)", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Preu d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Preu d'habitatge de segona mà", "var")}%""")
                        except IndexError:
                            st_metric(label="**Preu d'habitatge de segona mà** (€/m\u00b2)", value="No disponible")  
                    with right:
                        try:
                            st_metric(label="**Preu d'habitatge nou** (€/m\u00b2)", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Preu d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Preu d'habitatge nou", "var")}%""")
                        except IndexError:
                            st_metric(label="**Preu d'habitatge nou** (€/m\u00b2)", value="No disponible")  
                st.markdown("")
                st.markdown("")
                # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
                mostra_bloc_taules([
                    taula_bloc(lambda: table_trim(table_Catalunya, TAULES_PANTALLA_ANY_INICI, True, False).to_html(), table_trim(table_Catalunya, 2014, True, False), f"{selected_index}_Catalunya.xlsx"),
                    taula_bloc(lambda: table_year(table_Catalunya_y, 2014, True, False).to_html(), table_year(table_Catalunya_y, 2014, True, False), f"{selected_index}_Catalunya_anual.xlsx"),
                ])
                left_col, right_col = st.columns((1,1))
                with left_col:
                    st_plotly_chart(line_plotly(table_Catalunya, table_Catalunya.columns.tolist(), "Evolució trimestral dels preus per m\u00b2 construït per tipologia d'habitatge", "€/m\u00b2 construït"), use_container_width=True, responsive=True)
                with right_col:
                    st_plotly_chart(bar_plotly(table_Catalunya_y, table_Catalunya.columns.tolist(), "Evolució anual dels preus per m\u00b2 construït per tipologia d'habitatge", "€/m\u00b2 construït", 2014), use_container_width=True, responsive=True)
            if selected_index=="Superfície":
                min_year=2014
                st.subheader("SUPERFÍCIE EN M\u00b2 CONSTRUÏTS")
                st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
                table_Catalunya = tidy_Catalunya(DT_terr, ["Fecha", "supert_Catalunya", "supers_Catalunya", "supern_Catalunya"], f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Superfície mitjana total", "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana d'habitatge nou"])
                table_Catalunya_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha", "supert_Catalunya", "supers_Catalunya", "supern_Catalunya"], min_year, annual_upper_bound("supert_Catalunya"),["Any", "Superfície mitjana total", "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana d'habitatge nou"])
                with targetes_agrupades():
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label="**Superfície mitjana** (m\u00b2)", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Superfície mitjana total", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Superfície mitjana total", "var")}%""")
                        except IndexError:
                            st_metric(label="**Superfície mitjana** (m\u00b2)", value="No disponible")  
                    with center:
                        try:
                            st_metric(label="**Superfície d'habitatges de segona mà** (m\u00b2)", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Superfície mitjana d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Superfície mitjana d'habitatge de segona mà", "var")}%""")
                        except IndexError:
                            st_metric(label="**Superfície d'habitatges de segona mà** (m\u00b2)", value="No disponible")  
                    with right:
                        try:
                            st_metric(label="**Superfície d'habitatges nous** (m\u00b2)", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Superfície mitjana d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Superfície mitjana d'habitatge nou", "var")}%""")
                        except IndexError:
                            st_metric(label="**Superfície d'habitatges nous** (m\u00b2)", value="No disponible")   
                st.markdown("")
                st.markdown("")
                # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
                mostra_bloc_taules([
                    taula_bloc(lambda: table_trim(table_Catalunya, TAULES_PANTALLA_ANY_INICI, True, False).to_html(), table_trim(table_Catalunya, 2014, True, False), f"{selected_index}_Catalunya.xlsx"),
                    taula_bloc(lambda: table_year(table_Catalunya_y, 2014, True, False).to_html(), table_year(table_Catalunya_y, 2014, True, False), f"{selected_index}_Catalunya_anual.xlsx"),
                ])
                left_col, right_col = st.columns((1,1))
                with left_col:
                    st_plotly_chart(line_plotly(table_Catalunya, table_Catalunya.columns.tolist(), "Evolució trimestral de la superfície mitjana per tipologia d'habitatge", "m\u00b2 construïts"), use_container_width=True, responsive=True)
                with right_col:
                    st_plotly_chart(bar_plotly(table_Catalunya_y, table_Catalunya.columns.tolist(), "Evolució anual de la superfície mitjana per tipologia d'habitatge", "m\u00b2 construïts", 2014), use_container_width=True, responsive=True)   
        if selected_type=="Lloguer":
            st.subheader("MERCAT DE LLOGUER")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            min_year=2014
            table_Catalunya = tidy_Catalunya(DT_terr, ["Fecha", "trvivalq_Catalunya", "pmvivalq_Catalunya"], f"{str(min_year)}-01-01", max_trim_lloguer,["Data", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"])
            table_Catalunya_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha", "trvivalq_Catalunya",  "pmvivalq_Catalunya"], min_year, annual_upper_bound("trvivalq_Catalunya"),["Any", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"])
            with targetes_agrupades():
                left_col, right_col = st.columns((1,1))
                with left_col:
                    try:
                        st_metric(label="**Nombre de contractes de lloguer**", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Nombre de contractes de lloguer", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Nombre de contractes de lloguer", "var")}%""")
                    except IndexError:
                        st_metric(label="**Nombre de contractes de lloguer**", value="No disponible")
                with right_col:
                    try:
                        st_metric(label="**Rendes mitjanes de lloguer** (€/mes)", value=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Rendes mitjanes de lloguer", "level"):,.0f}""", delta=f"""{indicator_year(table_Catalunya_y, table_Catalunya, str(selected_year_n), "Rendes mitjanes de lloguer", "var")}%""")
                    except IndexError:
                        st_metric(label="**Rendes mitjanes de lloguer** (€/mes)", value="No disponible")
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_Catalunya, TAULES_PANTALLA_ANY_INICI, True).to_html(), table_trim(table_Catalunya, 2014, True), f"{selected_type}_Catalunya.xlsx"),
                taula_bloc(lambda: table_year(table_Catalunya_y, 2014, True).to_html(), table_year(table_Catalunya_y, 2014, True), f"{selected_type}_Catalunya_anual.xlsx"),
            ])
            left_col, right_col = st.columns((1,1))
            with left_col:
                st_plotly_chart(line_plotly(table_Catalunya, ["Rendes mitjanes de lloguer"], "Evolució trimestral de les rendes mitjanes de lloguer a Catalunya", "€/mes"), use_container_width=True, responsive=True)
                st_plotly_chart(line_plotly(table_Catalunya, ["Nombre de contractes de lloguer"], "Evolució trimestral dels contractes registrats d'habitatges en lloguer a Catalunya", "Nombre de contractes de lloguer"), use_container_width=True, responsive=True)
            with right_col:
                st_plotly_chart(bar_plotly(table_Catalunya_y, ["Rendes mitjanes de lloguer"], "Evolució anual de les rendes mitjanes de lloguer a Catalunya", "€/mes", 2005), use_container_width=True, responsive=True)   
                st_plotly_chart(bar_plotly(table_Catalunya_y, ["Nombre de contractes de lloguer"], "Evolució anual dels contractes registrats d'habitatges en lloguer a Catalunya", "Nombre de contractes de lloguer", 2005), use_container_width=True, responsive=True)  
if selected == "Catalunya":
    mostra_font(FONTS_INDICADORS["Catalunya"].get(selected_index) if selected_indicator == "Indicadors econòmics"
                else FONTS_INDICADORS["Territori"].get(selected_type))

if selected == "Províncies i àmbits":
    prov_names, ambit_names = CAT_PROVINCIES, CAT_AMBITS
    # La mateixa barra que la de tot Catalunya (territori, indicador i any) i, a fora del panell, la comparativa. L'any és el mateix
    # als dos nivells.
    fila_n1, panell = barra_seleccio()
    selected_type, selected_index = tipus_triat("provambit", _NAV_PROVAMBIT)
    # Mode comparativa: és un mode a part. Amb l'interruptor encès s'amaguen els filtres de la fitxa individual (territori,
    # indicador i any) i no es pinta la fitxa individual; només queda la comparativa. En apagar-lo tornen, amb el territori triat.
    _pa_comp = selected_type == "Venda" and bool(st.session_state.get("provambit_comparativa_toggle", False))
    _pa_memoria = st.session_state.get("_mem_provambit_territori", "Barcelona")
    with panell:
        if _pa_comp:
            # A la comparativa no es tria cap territori sol, però sí si es comparen províncies o àmbits.
            if "provambit_tipus_area" not in st.session_state:
                st.session_state["provambit_tipus_area"] = "Províncies" if _pa_memoria in prov_names else "Àmbits territorials"
            selected_option = st.radio("Tipus d'àrea geogràfica", ["Províncies", "Àmbits territorials"], horizontal=True, key="provambit_tipus_area", label_visibility="collapsed")
            _pa_noms = prov_names if selected_option == "Províncies" else ambit_names
            selected_geo = _pa_memoria if _pa_memoria in _pa_noms else ("Barcelona" if selected_option == "Províncies" else "Metropolità")
            selected_index = None
        else:
            selected_geo = selector_territori("provambit_territori", prov_names, ambit_names, _canvi_territori_indicadors)
            selected_option = "Províncies" if selected_geo in prov_names else "Àmbits territorials"
            selected_type, selected_index = tria_indicador("provambit", _NAV_PROVAMBIT)
            if selected_type == "Demografia":
                # La població és anual: només anys tancats, de 2016 en endavant (la secció comença el 2015 i el creixement necessita l'any anterior).
                available_years, index_year = year_selector_options(f"poptott_{selected_geo}", df_annual=DT_terr_y, start_year=2016, nomes_tancats=True)
                selected_year_n = selector_any("provambit_any_dem", available_years, available_years.index(index_year), etiqueta=False)
            else:
                available_years, index_year = year_selector_options(f"iniviv_{selected_geo}", df_quarterly=DT_terr, df_annual=DT_terr_y)
                selected_year_n = selector_any("catalunya_any", available_years, available_years.index(index_year), etiqueta=False)
    with fila_n1:
        if selected_type=="Venda":
            st.markdown('<div class="comparativa-toggle-anchor"></div>', unsafe_allow_html=True)
            provambit_comparativa_on = st.toggle("📊 Comparativa", key="provambit_comparativa_toggle")
    tanca_panell_indicador(fila_n1)
    if selected_type=="Demografia":
        seccio_demografia_territori(selected_geo, selected_year_n)
    if selected_type=="Venda":
        if provambit_comparativa_on:
            pa_locations_opcions = prov_names if selected_option == "Províncies" else ambit_names
            pa_label_singular = "província" if selected_option == "Províncies" else "àmbit territorial"
            pa_label_plural = "províncies" if selected_option == "Províncies" else "àmbits territorials"
            pa_suffix = "provincies" if selected_option == "Províncies" else "ambits"
            pa_bulk_label = f"Selecciona totes les {pa_label_plural}" if selected_option == "Províncies" else f"Selecciona tots els {pa_label_plural}"
            comp_pa_col1, comp_pa_col2 = st.columns((2, 1))
            with comp_pa_col2:
                st.markdown('<div style="height:28px"></div>', unsafe_allow_html=True)
                if st.button(pa_bulk_label, key="provambit_comparativa_add_all"):
                    st.session_state["provambit_comparativa_multiselect"] = pa_locations_opcions[:15]
            with comp_pa_col1:
                ancora_cerca()
                comp_pa_locations = multiselect_amb_memoria(
                    f"**Selecciona {pa_label_plural} a comparar:**", pa_locations_opcions,
                    "provambit_comparativa_multiselect", [selected_geo], max_selections=15,
                )
            if len(comp_pa_locations) < 2:
                st.info(f"Selecciona com a mínim 2 {pa_label_plural} per veure la comparativa.")
            else:
                comparativa_panell("provambit", comp_pa_locations, pa_suffix, pa_label_singular, desglossament=(selected_option == "Províncies"))
        if selected_option=="Àmbits territorials":
            if selected_index=="Producció":
                min_year=2008
                st.subheader(f"PRODUCCIÓ D'HABITATGES A L'ÀMBIT: {selected_geo.upper()}")
                st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
                table_province = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["iniviv_","iniviv_uni_", "iniviv_pluri_","finviv_","finviv_uni_", "finviv_pluri_"], selected_geo), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Habitatges iniciats","Habitatges iniciats unifamiliars", "Habitatges iniciats plurifamiliars", "Habitatges acabats", "Habitatges acabats unifamiliars", "Habitatges acabats plurifamiliars"])
                table_province_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"] + concatenate_lists(["iniviv_","iniviv_uni_", "iniviv_pluri_","finviv_","finviv_uni_", "finviv_pluri_"], selected_geo), min_year, annual_upper_bound(f"iniviv_{selected_geo}"),["Any","Habitatges iniciats","Habitatges iniciats unifamiliars", "Habitatges iniciats plurifamiliars", "Habitatges acabats", "Habitatges acabats unifamiliars", "Habitatges acabats plurifamiliars"])
                table_province_pluri = _tidy_produccio_web(DT_terr, ["Fecha"] + concatenate_lists(["iniviv_pluri_50m2_","iniviv_pluri_5175m2_", "iniviv_pluri_76100m2_","iniviv_pluri_101125m2_", "iniviv_pluri_126150m2_", "iniviv_pluri_150m2_"], selected_geo), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Plurifamiliar fins a 50m2","Plurifamiliar entre 51m2 i 75 m2", "Plurifamiliar entre 76m2 i 100m2","Plurifamiliar entre 101m2 i 125m2", "Plurifamiliar entre 126m2 i 150m2", "Plurifamiliar de més de 150m2"])
                table_province_uni = _tidy_produccio_web(DT_terr, ["Fecha"] + concatenate_lists(["iniviv_uni_50m2_","iniviv_uni_5175m2_", "iniviv_uni_76100m2_","iniviv_uni_101125m2_", "iniviv_uni_126150m2_", "iniviv_uni_150m2_"], selected_geo), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Unifamiliar fins a 50m2","Unifamiliar entre 51m2 i 75 m2", "Unifamiliar entre 76m2 i 100m2","Unifamiliar entre 101m2 i 125m2", "Unifamiliar entre 126m2 i 150m2", "Unifamiliar de més de 150m2"])
                with targetes_agrupades():
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label="**Habitatges iniciats**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges iniciats", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges iniciats", "var")}%""")
                        except IndexError:
                            st_metric(label="**Habitatges iniciats**", value="No disponible")
                    with center:
                        try:
                            st_metric(label="**Habitatges iniciats plurifamiliars**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges iniciats plurifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges iniciats plurifamiliars", "var")}%""")
                        except IndexError:
                            st_metric(label="**Habitatges iniciats plurifamiliars**", value="No disponible")
                    with right:
                        try:
                            st_metric(label="**Habitatges iniciats unifamiliars**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges iniciats unifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges iniciats unifamiliars", "var")}%""")
                        except IndexError:
                            st_metric(label="**Habitatges iniciats unifamiliars**", value="No disponible")
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label="**Habitatges acabats**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges acabats", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges acabats", "var")}%""")
                        except IndexError:
                            st_metric(label="**Habitatges acabats**", value="No disponible")
                    with center:
                        try:
                            st_metric(label="**Habitatges acabats plurifamiliars**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges acabats plurifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges acabats plurifamiliars", "var")}%""")
                        except IndexError:
                            st_metric(label="**Habitatges acabats plurifamiliars**", value="No disponible")
                    with right:
                        try:
                            st_metric(label="**Habitatges acabats unifamiliars**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges acabats unifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges acabats unifamiliars", "var")}%""")
                        except IndexError:
                            st_metric(label="**Habitatges acabats unifamiliars**", value="No disponible")
                selected_columns_ini = [col for col in table_province.columns.tolist() if col.startswith("Habitatges iniciats ")]
                selected_columns_fin = [col for col in table_province.columns.tolist() if col.startswith("Habitatges acabats ")]
                selected_columns_aux = ["Habitatges iniciats", "Habitatges acabats"]
                st.markdown("")
                st.markdown("")
                # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
                mostra_bloc_taules([
                    taula_bloc(lambda: table_trim(table_province, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_province, 2008), f"{selected_index}_{selected_geo}.xlsx"),
                    taula_bloc(lambda: table_year(table_province_y, 2014, rounded=False).to_html(), table_year(table_province_y, 2008, rounded=False), f"{selected_index}_{selected_geo}_anual.xlsx"),
                ])
                grafics_en_pestanyes("prod_ambits", [
                    ("Evolució", lambda: st_plotly_chart(line_plotly(table_province, selected_columns_aux, "Evolució trimestral de la producció d'habitatges", "Nombre d'habitatges"), use_container_width=True, responsive=True), lambda: st_plotly_chart(bar_plotly(table_province_y, selected_columns_aux, "Evolució anual de la producció d'habitatges", "Nombre d'habitatges", 2005), use_container_width=True, responsive=True)),
                    ("Per tipologia",
                     lambda: _tipologia_web(DT_terr, selected_geo, table_province, selected_columns_ini, "iniviv", "2013T1", max_year),
                     lambda: _tipologia_web(DT_terr, selected_geo, table_province, selected_columns_fin, "finviv", "2013T1", max_year)),
                    ("Per superfície",
                     lambda: _superficie_web(DT_terr, selected_geo, table_province, table_province_pluri, "pluri", max_year),
                     lambda: _superficie_web(DT_terr, selected_geo, table_province, table_province_uni, "uni", max_year)),
                ])
            if selected_index=="Compravendes":
                min_year=2014
                st.subheader(f"COMPRAVENDES D'HABITATGE A L'ÀMBIT: {selected_geo.upper()}")
                st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
                table_province = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], selected_geo), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"])
                table_province_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], selected_geo), min_year, annual_upper_bound(f"trvivt_{selected_geo}"),["Any", "Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"])
                with targetes_agrupades():
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label="**Compravendes d'habitatge total**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Compravendes d'habitatge total", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Compravendes d'habitatge total", "var")}%""")
                        except IndexError:
                            st_metric(label="**Compravendes d'habitatge total**", value="No disponible")
                    with center:
                        try:
                            st_metric(label="**Compravendes d'habitatge de segona mà**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Compravendes d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Compravendes d'habitatge de segona mà", "var")}%""")
                        except IndexError:
                            st_metric(label="**Compravendes d'habitatge de segona mà**", value="No disponible")
                    with right:
                        try:
                            st_metric(label="**Compravendes d'habitatge nou**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Compravendes d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Compravendes d'habitatge nou", "var")}%""")
                        except IndexError:
                            st_metric(label="**Compravendes d'habitatge nou**", value="No disponible")
                st.markdown("")
                st.markdown("")
                # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
                mostra_bloc_taules([
                    taula_bloc(lambda: table_trim(table_province, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_province, 2014), f"{selected_index}_{selected_geo}.xlsx"),
                    taula_bloc(lambda: table_year(table_province_y, 2014, rounded=False).to_html(), table_year(table_province_y, 2014, rounded=False), f"{selected_index}_{selected_geo}_anual.xlsx"),
                ])

                left_col, right_col = st.columns((1,1))
                with left_col:
                    st_plotly_chart(line_plotly(table_province, table_province.columns.tolist(), "Evolució trimestral de les compravendes d'habitatge per tipologia", "Nombre de compravendes"), use_container_width=True, responsive=True)
                with right_col:
                    st_plotly_chart(bar_plotly(table_province_y, table_province.columns.tolist(), "Evolució anual de les compravendes d'habitatge per tipologia", "Nombre de compravendes", 2005), use_container_width=True, responsive=True) 
            if selected_index=="Preus":
                min_year=2014
                st.subheader(f"PREUS PER M\u00b2 CONSTRUÏT D'HABITATGE A L'ÀMBIT: {selected_geo.upper()}")
                st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
                table_province = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["prvivt_", "prvivs_", "prvivn_"], selected_geo), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"])
                table_province_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"] + concatenate_lists(["prvivt_", "prvivs_", "prvivn_"], selected_geo), min_year, annual_upper_bound(f"prvivt_{selected_geo}"),["Any", "Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"])
                with targetes_agrupades():
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label="**Preu d'habitatge total** (€/m\u00b2)", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Preu d'habitatge total", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Preu d'habitatge total", "var")}%""")
                        except IndexError:
                            st_metric(label="**Preu d'habitatge total** (€/m\u00b2)", value="No disponible")
                    with center:
                        try:
                            st_metric(label="**Preu d'habitatge de segona mà** (€/m\u00b2)", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Preu d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Preu d'habitatge de segona mà", "var")}%""")
                        except IndexError:
                            st_metric(label="**Preu d'habitatge de segona mà** (€/m\u00b2)", value="No disponible")
                    with right:
                        try:
                            st_metric(label="**Preu d'habitatge nou** (€/m\u00b2)", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Preu d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Preu d'habitatge nou", "var")}%""") 
                        except IndexError:
                            st_metric(label="**Preu d'habitatge nou** (€/m\u00b2)", value="No disponible")
                st.markdown("")
                st.markdown("")
                # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
                mostra_bloc_taules([
                    taula_bloc(lambda: table_trim(table_province, TAULES_PANTALLA_ANY_INICI, True, False).to_html(), table_trim(table_province, 2014, True, False), f"{selected_index}_{selected_geo}.xlsx"),
                    taula_bloc(lambda: table_year(table_province_y, 2014, True, False).to_html(), table_year(table_province_y, 2014, True, False), f"{selected_index}_{selected_geo}_anual.xlsx"),
                ])

                left_col, right_col = st.columns((1,1))
                with left_col:
                    st_plotly_chart(line_plotly(table_province, table_province.columns.tolist(), "Evolució trimestral dels preus per m\u00b2 construït per tipologia d'habitatge", "€/m\u00b2 construït"), use_container_width=True, responsive=True)
                with right_col:
                    st_plotly_chart(bar_plotly(table_province_y, table_province.columns.tolist(), "Evolució anual dels preus per m\u00b2 construït per tipologia d'habitatge", "€/m\u00b2 construït", 2005), use_container_width=True, responsive=True) 
            if selected_index=="Superfície":
                min_year=2014
                st.subheader(f"SUPERFÍCIE EN M\u00b2 CONSTRUÏTS D'HABITATGE A L'ÀMBIT: {selected_geo.upper()}")
                st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
                table_province = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["supert_", "supers_", "supern_"], selected_geo), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Superfície mitjana total", "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana d'habitatge nou"])
                table_province_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"]  + concatenate_lists(["supert_", "supers_", "supern_"], selected_geo), min_year, annual_upper_bound(f"supert_{selected_geo}"),["Any","Superfície mitjana total", "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana d'habitatge nou"])
                with targetes_agrupades():
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label="**Superfície mitjana** (m\u00b2)", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Superfície mitjana total", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Superfície mitjana total", "var")}%""")
                        except IndexError:
                            st_metric(label="**Superfície mitjana** (m\u00b2)", value="No disponible")
                    with center:
                        try:
                            st_metric(label="**Superfície d'habitatges de segona mà** (m\u00b2)", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Superfície mitjana d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Superfície mitjana d'habitatge de segona mà", "var")}%""")
                        except IndexError:
                            st_metric(label="**Superfície d'habitatges de segona mà** (m\u00b2)", value="No disponible")
                    with right:
                        try:
                            st_metric(label="**Superfície d'habitatges nous** (m\u00b2)", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Superfície mitjana d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Superfície mitjana d'habitatge nou", "var")}%""")
                        except IndexError:
                            st_metric(label="**Superfície d'habitatges nous** (m\u00b2)", value="No disponible")
                st.markdown("")
                st.markdown("")
                # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
                mostra_bloc_taules([
                    taula_bloc(lambda: table_trim(table_province, TAULES_PANTALLA_ANY_INICI, True, False).to_html(), table_trim(table_province, 2014, True, False), f"{selected_index}_{selected_geo}.xlsx"),
                    taula_bloc(lambda: table_year(table_province_y, 2014, True, False).to_html(), table_year(table_province_y, 2014, True, False), f"{selected_index}_{selected_geo}_anual.xlsx"),
                ])
                left_col, right_col = st.columns((1,1))
                with left_col:
                    st_plotly_chart(line_plotly(table_province, table_province.columns.tolist(), "Evolució trimestral de la superfície mitjana en m\u00b2 construïts per tipologia d'habitatge", "m\u00b2 construït"), use_container_width=True, responsive=True)
                with right_col:
                    st_plotly_chart(bar_plotly(table_province_y, table_province.columns.tolist(), "Evolució anual de la superfície mitjana en m\u00b2 construïts per tipologia d'habitatge", "m\u00b2 construït", 2005), use_container_width=True, responsive=True) 
        if selected_option=="Províncies":
            if selected_index=="Producció":
                min_year=2008
                st.subheader(f"PRODUCCIÓ D'HABITATGES A {selected_geo.upper()}")
                st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
                table_province_m = tidy_Catalunya_m(DT_monthly, ["Fecha"] + concatenate_lists(["iniviv_","finviv_"], selected_geo), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Habitatges iniciats", "Habitatges acabats"])     
                table_province = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["iniviv_","iniviv_uni_", "iniviv_pluri_","finviv_","finviv_uni_", "finviv_pluri_"], selected_geo), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Habitatges iniciats","Habitatges iniciats unifamiliars", "Habitatges iniciats plurifamiliars", "Habitatges acabats", "Habitatges acabats unifamiliars", "Habitatges acabats plurifamiliars"])
                table_province_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"] + concatenate_lists(["iniviv_","iniviv_uni_", "iniviv_pluri_", "calprovgene_","finviv_","finviv_uni_", "finviv_pluri_", "caldefgene_"], selected_geo), min_year, annual_upper_bound(f"iniviv_{selected_geo}"),["Any","Habitatges iniciats","Habitatges iniciats unifamiliars", "Habitatges iniciats plurifamiliars", "Qualificacions provisionals d'HPO", "Habitatges acabats", "Habitatges acabats unifamiliars", "Habitatges acabats plurifamiliars", "Qualificacions definitives d'HPO"])
                table_province_pluri = _tidy_produccio_web(DT_terr, ["Fecha"] + concatenate_lists(["iniviv_pluri_50m2_","iniviv_pluri_5175m2_", "iniviv_pluri_76100m2_","iniviv_pluri_101125m2_", "iniviv_pluri_126150m2_", "iniviv_pluri_150m2_"], selected_geo), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Plurifamiliar fins a 50m2","Plurifamiliar entre 51m2 i 75 m2", "Plurifamiliar entre 76m2 i 100m2","Plurifamiliar entre 101m2 i 125m2", "Plurifamiliar entre 126m2 i 150m2", "Plurifamiliar de més de 150m2"])
                table_province_uni = _tidy_produccio_web(DT_terr, ["Fecha"] + concatenate_lists(["iniviv_uni_50m2_","iniviv_uni_5175m2_", "iniviv_uni_76100m2_","iniviv_uni_101125m2_", "iniviv_uni_126150m2_", "iniviv_uni_150m2_"], selected_geo), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Unifamiliar fins a 50m2","Unifamiliar entre 51m2 i 75 m2", "Unifamiliar entre 76m2 i 100m2","Unifamiliar entre 101m2 i 125m2", "Unifamiliar entre 126m2 i 150m2", "Unifamiliar de més de 150m2"])
                with targetes_agrupades():
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label="**Habitatges iniciats**", value=f"""{indicator_year(table_province_y, table_province_m, str(selected_year_n), "Habitatges iniciats", "level", df_aux_alt=table_province, per_cobertura=True):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province_m, str(selected_year_n), "Habitatges iniciats", "var", "month", df_aux_alt=table_province, per_cobertura=True)}%""")
                        except IndexError:
                            st_metric(label="**Habitatges iniciats**", value="No disponible")          
                    with center:
                        try:
                            st_metric(label="**Habitatges iniciats plurifamiliars**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges iniciats plurifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges iniciats plurifamiliars", "var")}%""")
                        except IndexError:
                            st_metric(label="**Habitatges iniciats plurifamiliars**", value="No disponible")
                    with right:
                        try:
                            st_metric(label="**Habitatges iniciats unifamiliars**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges iniciats unifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges iniciats unifamiliars", "var")}%""")
                        except IndexError:
                            st_metric(label="**Habitatges iniciats unifamiliars**", value="No disponible")
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label="**Habitatges acabats**", value=f"""{indicator_year(table_province_y, table_province_m, str(selected_year_n), "Habitatges acabats", "level", df_aux_alt=table_province, per_cobertura=True):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province_m, str(selected_year_n), "Habitatges acabats", "var", "month", df_aux_alt=table_province, per_cobertura=True)}%""")
                        except IndexError:
                            st_metric(label="**Habitatges acabats**", value="No disponible")      
                    with center:
                        try:
                            st_metric(label="**Habitatges acabats plurifamiliars**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges acabats plurifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges acabats plurifamiliars", "var")}%""")
                        except IndexError:
                            st_metric(label="**Habitatges acabats plurifamiliars**", value="No disponible")
                    with right:
                        try:
                            st_metric(label="**Habitatges acabats unifamiliars**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges acabats unifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Habitatges acabats unifamiliars", "var")}%""")
                        except IndexError:
                            st_metric(label="**Habitatges acabats unifamiliars**", value="No disponible")

                selected_columns_ini = [col for col in table_province.columns.tolist() if col.startswith("Habitatges iniciats ")]
                selected_columns_fin = [col for col in table_province.columns.tolist() if col.startswith("Habitatges acabats ")]
                selected_columns_aux = ["Habitatges iniciats", "Habitatges acabats"]
                st.markdown("")
                st.markdown("")
                # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
                mostra_bloc_taules([
                    taula_bloc(lambda: table_trim(table_province, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_province, 2008), f"{selected_index}_{selected_geo}.xlsx"),
                    taula_bloc(lambda: table_year(table_province_y, 2014, rounded=False).to_html(), table_year(table_province_y, 2008, rounded=False), f"{selected_index}_{selected_geo}_anual.xlsx"),
                ])
                grafics_en_pestanyes("prod_provincies", [
                    ("Evolució", lambda: st_plotly_chart(line_plotly(table_province, selected_columns_aux, "Evolució trimestral de la producció d'habitatges", "Nombre d'habitatges"), use_container_width=True, responsive=True), lambda: st_plotly_chart(bar_plotly(table_province_y, selected_columns_aux, "Evolució anual de la producció d'habitatges", "Nombre d'habitatges", 2005), use_container_width=True, responsive=True)),
                    ("Per tipologia",
                     lambda: _tipologia_web(DT_terr, selected_geo, table_province, selected_columns_ini, "iniviv", "2013T1", max_year),
                     lambda: _tipologia_web(DT_terr, selected_geo, table_province, selected_columns_fin, "finviv", "2013T1", max_year)),
                    ("Per superfície",
                     lambda: _superficie_web(DT_terr, selected_geo, table_province, table_province_pluri, "pluri", max_year),
                     lambda: _superficie_web(DT_terr, selected_geo, table_province, table_province_uni, "uni", max_year)),
                ])
            if selected_index=="Compravendes":
                min_year=2014
                st.subheader(f"COMPRAVENDES D'HABITATGE A {selected_geo.upper()}")
                st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
                table_province = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], selected_geo), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"])
                table_province_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"]  + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], selected_geo), min_year, annual_upper_bound(f"trvivt_{selected_geo}"),["Any","Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"])
                with targetes_agrupades():
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label="**Compravendes d'habitatge total**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Compravendes d'habitatge total", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Compravendes d'habitatge total", "var")}%""")
                        except IndexError:
                            st_metric(label="**Compravendes d'habitatge total**", value="No disponible")
                    with center:
                        try:
                            st_metric(label="**Compravendes d'habitatge de segona mà**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Compravendes d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Compravendes d'habitatge de segona mà", "var")}%""")
                        except IndexError:
                            st_metric(label="**Compravendes d'habitatge de segona mà**", value="No disponible")
                    with right:
                        try:
                            st_metric(label="**Compravendes d'habitatge nou**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Compravendes d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Compravendes d'habitatge nou", "var")}%""")
                        except IndexError:
                            st_metric(label="**Compravendes d'habitatge nou**", value="No disponible")
                st.markdown("")
                st.markdown("")
                # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
                mostra_bloc_taules([
                    taula_bloc(lambda: table_trim(table_province, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_province, 2014), f"{selected_index}_{selected_geo}.xlsx"),
                    taula_bloc(lambda: table_year(table_province_y, 2014, rounded=False).to_html(), table_year(table_province_y, 2014, rounded=False), f"{selected_index}_{selected_geo}_anual.xlsx"),
                ])

                st.markdown('<div class="sel-centrat-anchor grafics-pestanyes-anchor"></div>', unsafe_allow_html=True)
                apartat = pestanyes_apartats(["Tipologia", "Característiques"], "compravendes_apartat_provincies")
                if apartat == "Tipologia":
                    left_col, right_col = st.columns((1,1))
                    with left_col:
                        st_plotly_chart(line_plotly(table_province, table_province.columns.tolist(), "Evolució trimestral de les compravendes d'habitatge per tipologia", "Nombre de compravendes"), use_container_width=True, responsive=True)
                    with right_col:
                        st_plotly_chart(bar_plotly(table_province_y, table_province.columns.tolist(), "Evolució anual de les compravendes d'habitatge per tipologia", "Nombre de compravendes", 2005), use_container_width=True, responsive=True)     
                else:
                    mostra_compravendes_desglossament(selected_geo, selected_geo, selected_year_n, selected_geo)
            if selected_index=="Preus":
                min_year=2014
                st.subheader(f"PREUS PER M\u00b2 CONSTRUÏT D'HABITATGE A {selected_geo.upper()}")
                st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
                table_province = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["prvivt_", "prvivs_", "prvivn_"], selected_geo), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"])
                table_province_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"]  + concatenate_lists(["prvivt_", "prvivs_", "prvivn_"], selected_geo), min_year, annual_upper_bound(f"prvivt_{selected_geo}"),["Any","Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"])
                with targetes_agrupades():
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label="**Preu d'habitatge total** (€/m\u00b2)", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Preu d'habitatge total", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Preu d'habitatge total", "var")}%""")
                        except IndexError:
                            st_metric(label="**Preu d'habitatge total** (€/m\u00b2)", value="No disponible")
                    with center:
                        try:
                            st_metric(label="**Preu d'habitatge de segona mà** (€/m\u00b2)", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Preu d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Preu d'habitatge de segona mà", "var")}%""")
                        except IndexError:
                            st_metric(label="**Preu d'habitatge de segona mà** (€/m\u00b2)", value="No disponible")
                    with right:
                        try:
                            st_metric(label="**Preu d'habitatge nou** (€/m\u00b2)", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Preu d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Preu d'habitatge nou", "var")}%""")
                        except IndexError:
                            st_metric(label="**Preu d'habitatge nou** (€/m\u00b2)", value="No disponible")
                st.markdown("")
                st.markdown("")
                # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
                mostra_bloc_taules([
                    taula_bloc(lambda: table_trim(table_province, TAULES_PANTALLA_ANY_INICI, True, False).to_html(), table_trim(table_province, 2014, True, False), f"{selected_index}_{selected_geo}.xlsx"),
                    taula_bloc(lambda: table_year(table_province_y, 2014, True, False).to_html(), table_year(table_province_y, 2014, True, False), f"{selected_index}_{selected_geo}_anual.xlsx"),
                ])
                left_col, right_col = st.columns((1,1))
                with left_col:
                    st_plotly_chart(line_plotly(table_province, table_province.columns.tolist(), "Evolució trimestral dels preus per m\u00b2 construït per tipologia d'habitatge", "€/m\u00b2 construït"), use_container_width=True, responsive=True)
                with right_col:
                    st_plotly_chart(bar_plotly(table_province_y, table_province.columns.tolist(), "Evolució anual dels preus per m\u00b2 construït per tipologia d'habitatge", "€/m\u00b2 construït", 2005), use_container_width=True, responsive=True)     
                
            if selected_index=="Superfície":
                min_year=2014
                st.subheader(f"SUPERFÍCIE EN M\u00b2 CONSTRUÏTS D'HABITATGE A {selected_geo.upper()}")
                st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
                table_province = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["supert_", "supers_", "supern_"], selected_geo), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Superfície mitjana total", "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana d'habitatge nou"])
                table_province_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"]  + concatenate_lists(["supert_", "supers_", "supern_"], selected_geo), min_year, annual_upper_bound(f"supert_{selected_geo}"),["Any","Superfície mitjana total", "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana d'habitatge nou"])
                with targetes_agrupades():
                    left, center, right = st.columns((1,1,1))
                    with left:
                        try:
                            st_metric(label="**Superfície mitjana** (m\u00b2)", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Superfície mitjana total", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Superfície mitjana total", "var")}%""")
                        except IndexError:
                            st_metric(label="**Superfície mitjana** (m\u00b2)", value="No disponible")
                    with center:
                        try:
                            st_metric(label="**Superfície d'habitatges de segona mà** (m\u00b2)", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Superfície mitjana d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Superfície mitjana d'habitatge de segona mà", "var")}%""")
                        except IndexError:
                            st_metric(label="**Superfície d'habitatges de segona mà** (m\u00b2)", value="No disponible")
                    with right:
                        try:
                            st_metric(label="**Superfície d'habitatges nous** (m\u00b2)", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Superfície mitjana d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Superfície mitjana d'habitatge nou", "var")}%""")
                        except IndexError:
                            st_metric(label="**Superfície d'habitatges nous** (m\u00b2)", value="No disponible")
                st.markdown("")
                st.markdown("")
                # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
                mostra_bloc_taules([
                    taula_bloc(lambda: table_trim(table_province, TAULES_PANTALLA_ANY_INICI, True, False).to_html(), table_trim(table_province, 2014, True, False), f"{selected_index}_{selected_geo}.xlsx"),
                    taula_bloc(lambda: table_year(table_province_y, 2014, True, False).to_html(), table_year(table_province_y, 2014, True, False), f"{selected_index}_{selected_geo}_anual.xlsx"),
                ])
                left_col, right_col = st.columns((1,1))
                with left_col:
                    st_plotly_chart(line_plotly(table_province, table_province.columns.tolist(), "Evolució trimestral de la superfície mitjana per tipologia d'habitatge", "m\u00b2 construït"), use_container_width=True, responsive=True)
                with right_col:
                    st_plotly_chart(bar_plotly(table_province_y, table_province.columns.tolist(), "Evolució anual de la superfície mitjana per tipologia d'habitatge", "m\u00b2 construït", 2005), use_container_width=True, responsive=True)

    if selected_type=="Lloguer":
        if selected_option=="Àmbits territorials":
            min_year=2014
            st.subheader(f"MERCAT DE LLOGUER A L'ÀMBIT: {selected_geo.upper()}")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_province = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["trvivalq_", "pmvivalq_"], selected_geo), f"{str(min_year)}-01-01", max_trim_lloguer,["Data", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"])
            table_province_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"]  + concatenate_lists(["trvivalq_", "pmvivalq_"], selected_geo), min_year, annual_upper_bound(f"trvivalq_{selected_geo}"),["Any","Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"])
            with targetes_agrupades():
                left_col, right_col = st.columns((1,1))
                with left_col:
                    try:
                        st_metric(label="**Nombre de contractes de lloguer**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Nombre de contractes de lloguer", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Nombre de contractes de lloguer", "var")}%""")
                    except IndexError:
                        st_metric(label="**Nombre de contractes de lloguer**", value="No disponible")
                with right_col:
                    try:
                        st_metric(label="**Rendes mitjanes de lloguer** (€/mes)", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Rendes mitjanes de lloguer", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Rendes mitjanes de lloguer", "var")}%""")
                    except IndexError:
                        st_metric(label="**Rendes mitjanes de lloguer** (€/mes)", value="No disponible")
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_province, TAULES_PANTALLA_ANY_INICI, rounded=True).to_html(), table_trim(table_province, 2014, rounded=True), f"{selected_type}_{selected_geo}.xlsx"),
                taula_bloc(lambda: table_year(table_province_y, 2014, rounded=True).to_html(), table_year(table_province_y, 2014, rounded=True), f"{selected_type}_{selected_geo}_anual.xlsx"),
            ])
            left_col, right_col = st.columns((1,1))
            with left_col:
                st_plotly_chart(line_plotly(table_province, ["Rendes mitjanes de lloguer"], "Evolució trimestral de les rendes mitjanes de lloguer", "€/mes"), use_container_width=True, responsive=True)
                st_plotly_chart(line_plotly(table_province, ["Nombre de contractes de lloguer"], "Evolució trimestral dels contractes registrats d'habitatges en lloguer", "Nombre de contractes"), use_container_width=True, responsive=True)
            with right_col:
                st_plotly_chart(bar_plotly(table_province_y, ["Rendes mitjanes de lloguer"], "Evolució anual de les rendes mitjanes de lloguer", "€/mes", 2005), use_container_width=True, responsive=True)
                st_plotly_chart(bar_plotly(table_province_y, ["Nombre de contractes de lloguer"], "Evolució anual dels contractes registrats d'habitatges en lloguer", "Nombre de contractes", 2005), use_container_width=True, responsive=True)
        if selected_option=="Províncies":
            min_year=2014
            st.subheader(f"MERCAT DE LLOGUER A {selected_geo.upper()}")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_province = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["trvivalq_", "pmvivalq_"], selected_geo), f"{str(min_year)}-01-01", max_trim_lloguer,["Data", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"])
            table_province_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"]  + concatenate_lists(["trvivalq_", "pmvivalq_"], selected_geo), min_year, annual_upper_bound(f"trvivalq_{selected_geo}"),["Any","Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"])
            with targetes_agrupades():
                left_col, right_col = st.columns((1,1))
                with left_col:
                    try:
                        st_metric(label="**Nombre de contractes de lloguer**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Nombre de contractes de lloguer", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Nombre de contractes de lloguer", "var")}%""")
                    except IndexError:
                        st_metric(label="**Nombre de contractes de lloguer**", value="No disponible")
                with right_col:
                    try:
                        st_metric(label="**Rendes mitjanes de lloguer** (€/mes)", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Rendes mitjanes de lloguer", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Rendes mitjanes de lloguer", "var")}%""")
                    except IndexError:
                        st_metric(label="**Rendes mitjanes de lloguer** (€/mes)", value="No disponible")
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_province, TAULES_PANTALLA_ANY_INICI, rounded=True).to_html(), table_trim(table_province, 2014, rounded=True), f"{selected_type}_{selected_geo}.xlsx"),
                taula_bloc(lambda: table_year(table_province_y, 2014, rounded=True).to_html(), table_year(table_province_y, 2014, rounded=True), f"{selected_type}_{selected_geo}_anual.xlsx"),
            ])
            left_col, right_col = st.columns((1,1))
            with left_col:
                st_plotly_chart(line_plotly(table_province, ["Rendes mitjanes de lloguer"], "Evolució trimestral de les rendes mitjanes de lloguer", "€/mes"), use_container_width=True, responsive=True)
                st_plotly_chart(line_plotly(table_province, ["Nombre de contractes de lloguer"], "Evolució trimestral dels contractes registrats d'habitatges en lloguer", "Nombre de contractes"), use_container_width=True, responsive=True)
            with right_col:
                st_plotly_chart(bar_plotly(table_province_y, ["Rendes mitjanes de lloguer"], "Evolució anual de les rendes mitjanes de lloguer", "€/mes", 2005), use_container_width=True, responsive=True)
                st_plotly_chart(bar_plotly(table_province_y, ["Nombre de contractes de lloguer"], "Evolució anual dels contractes registrats d'habitatges en lloguer", "Nombre de contractes", 2005), use_container_width=True, responsive=True)

if selected == "Províncies i àmbits":
    mostra_font(FONTS_INDICADORS["Territori"].get(selected_type))

if selected=="Comarques":
    fila_n1, panell = barra_seleccio()
    selected_type, selected_index = tipus_triat("comarques", _NAV_COMARQUES)
    # Mode comparativa exclusiu (vegeu Províncies i àmbits): sense filtres ni fitxa individual mentre l'interruptor és encès.
    # Només a Venda, com a Municipis i Districtes: la comparativa no té cap apartat de lloguer, i des de Lloguer obria
    # Producció amb la font del lloguer (INCASÒL) al peu.
    _com_comp = selected_type == "Venda" and bool(st.session_state.get("comarca_comparativa_toggle", False))
    with panell:
        if _com_comp:
            selected_com = st.session_state.get("_mem_comarques_selector_comarca", "Barcelonès")
            selected_index = None
        else:
            selected_com = selectbox_amb_memoria("Comarca", comarques_disponibles(), "comarques_selector_comarca", "Barcelonès", cerca=True, label_visibility="collapsed")
            selected_type, selected_index = tria_indicador("comarques", _NAV_COMARQUES)
            if selected_type == "Demografia":
                available_years, index_year = year_selector_options(f"poptott_{_nom_pob(selected_com)}", df_annual=DT_terr_y, start_year=2016, nomes_tancats=True)
                available_years = [a for a in available_years if pd.notna(_dades_demografia(selected_com)["pob"].get(int(a), np.nan))]
                selected_year_n = selector_any("comarques_any_dem", available_years, available_years.index(index_year) if index_year in available_years else len(available_years) - 1, etiqueta=False)
            else:
                available_years, index_year = year_selector_options(f"iniviv_{selected_com}", df_quarterly=DT_terr, df_annual=DT_terr_y)
                # El Lluçanès té compravendes, preus, superfícies i lloguer des del 2023: no s'ofereixen els anys anteriors a la sèrie.
                _pref = "trvivalq_" if selected_type == "Lloguer" else {"Compravendes": "trvivt_", "Preus": "prvivt_", "Superfície": "supert_"}.get(selected_index)
                if _pref and f"{_pref}{selected_com}" in DT_terr_y.columns:
                    _anys_dada = pd.to_numeric(DT_terr_y.loc[DT_terr_y[f"{_pref}{selected_com}"].notna(), "Fecha"].astype(str).str[:4])
                    if len(_anys_dada):
                        available_years = [a for a in available_years if int(a) >= _anys_dada.min()]
                selected_year_n = selector_any("comarques_any", available_years, available_years.index(index_year), etiqueta=False)
    comarca_comparativa_on = False
    with fila_n1:
        if selected_type == "Venda":
            st.markdown('<div class="comparativa-toggle-anchor"></div>', unsafe_allow_html=True)
            comarca_comparativa_on = st.toggle("📊 Comparativa", key="comarca_comparativa_toggle")
    tanca_panell_indicador(fila_n1)

    if selected_type == "Demografia":
        seccio_demografia_territori(selected_com, selected_year_n)

    if comarca_comparativa_on:
        comp_com_col1, comp_com_col2 = st.columns((2, 1))
        with comp_com_col1:
            ancora_cerca()
            comp_com_filter_prov = st.selectbox(
                "Filtra per província (opcional, per acotar la llista de comarques):",
                ["(Totes)"] + sorted(maestro_mun["Província_comarca"].unique().tolist()), key="comarca_comparativa_filter_prov",
            )
        if comp_com_filter_prov != "(Totes)":
            comarques_opcions = comarques_disponibles(comp_com_filter_prov)
        else:
            comarques_opcions = comarques_disponibles()
        with comp_com_col2:
            st.markdown('<div style="height:28px"></div>', unsafe_allow_html=True)
            if st.button("Afegir totes les comarques de la província", key="comarca_comparativa_add_all", disabled=(comp_com_filter_prov == "(Totes)")):
                st.session_state["comarca_comparativa_multiselect"] = comarques_opcions[:15]
                if len(comarques_opcions) > 15:
                    st.warning(f"La província té {len(comarques_opcions)} comarques: només se n'han afegit les 15 primeres.")
        ancora_cerca()
        comp_com_locations = multiselect_amb_memoria(
            "**Selecciona comarques a comparar:**", comarques_opcions,
            "comarca_comparativa_multiselect", [selected_com], max_selections=15,
        )
        if len(comp_com_locations) < 2:
            st.info("Selecciona com a mínim 2 comarques per veure la comparativa.")
        else:
            comparativa_panell("com", comp_com_locations, "comarques", "comarca")
    if selected_type=="Venda":
        if selected_index=="Producció":
            min_year=2008
            st.subheader(f"PRODUCCIÓ D'HABITATGES A LA COMARCA: {selected_com.upper()}")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_com_m = tidy_Catalunya_m(DT_monthly, ["Fecha"] + concatenate_lists(["iniviv_","finviv_"], selected_com), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Habitatges iniciats", "Habitatges acabats"])     
            table_com = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["iniviv_","iniviv_uni_", "iniviv_pluri_","finviv_","finviv_uni_", "finviv_pluri_"], selected_com), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Habitatges iniciats","Habitatges iniciats unifamiliars", "Habitatges iniciats plurifamiliars", "Habitatges acabats", "Habitatges acabats unifamiliars", "Habitatges acabats plurifamiliars"])
            table_com_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"] + concatenate_lists(["iniviv_","iniviv_uni_", "iniviv_pluri_", "calprovgene_","finviv_","finviv_uni_", "finviv_pluri_", "caldefgene_"], selected_com), min_year, annual_upper_bound(f"iniviv_{selected_com}"),["Any","Habitatges iniciats","Habitatges iniciats unifamiliars", "Habitatges iniciats plurifamiliars", "Qualificacions provisionals d'HPO", "Habitatges acabats", "Habitatges acabats unifamiliars", "Habitatges acabats plurifamiliars", "Qualificacions definitives d'HPO"])
            table_com_pluri = _tidy_produccio_web(DT_terr, ["Fecha"] + concatenate_lists(["iniviv_pluri_50m2_","iniviv_pluri_5175m2_", "iniviv_pluri_76100m2_","iniviv_pluri_101125m2_", "iniviv_pluri_126150m2_", "iniviv_pluri_150m2_"], selected_com), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Plurifamiliar fins a 50m2","Plurifamiliar entre 51m2 i 75 m2", "Plurifamiliar entre 76m2 i 100m2","Plurifamiliar entre 101m2 i 125m2", "Plurifamiliar entre 126m2 i 150m2", "Plurifamiliar de més de 150m2"])
            table_com_uni = _tidy_produccio_web(DT_terr, ["Fecha"] + concatenate_lists(["iniviv_uni_50m2_","iniviv_uni_5175m2_", "iniviv_uni_76100m2_","iniviv_uni_101125m2_", "iniviv_uni_126150m2_", "iniviv_uni_150m2_"], selected_com), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Unifamiliar fins a 50m2","Unifamiliar entre 51m2 i 75 m2", "Unifamiliar entre 76m2 i 100m2","Unifamiliar entre 101m2 i 125m2", "Unifamiliar entre 126m2 i 150m2", "Unifamiliar de més de 150m2"])
            with targetes_agrupades():
                left, center, right = st.columns((1,1,1))
                with left:
                    try:
                        st_metric(label="**Habitatges iniciats**", value=f"""{indicator_year(table_com_y, table_com_m, str(selected_year_n), "Habitatges iniciats", "level", df_aux_alt=table_com, per_cobertura=True):,.0f}""", delta=f"""{indicator_year(table_com_y, table_com_m, str(selected_year_n), "Habitatges iniciats", "var", "month", df_aux_alt=table_com, per_cobertura=True)}%""")
                    except IndexError:
                        st_metric(label="**Habitatges iniciats**", value="No disponible")
                with center:
                    try:
                        st_metric(label="**Habitatges iniciats plurifamiliars**", value=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Habitatges iniciats plurifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Habitatges iniciats plurifamiliars", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges iniciats plurifamiliars**", value="No disponible")
                with right:
                    try:
                        st_metric(label="**Habitatges iniciats unifamiliars**", value=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Habitatges iniciats unifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Habitatges iniciats unifamiliars", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges iniciats unifamiliars**", value="No disponible")
                left, center, right = st.columns((1,1,1))
                with left:
                    try:
                        st_metric(label="**Habitatges acabats**", value=f"""{indicator_year(table_com_y, table_com_m, str(selected_year_n), "Habitatges acabats", "level", df_aux_alt=table_com, per_cobertura=True):,.0f}""", delta=f"""{indicator_year(table_com_y, table_com_m, str(selected_year_n), "Habitatges acabats", "var", "month", df_aux_alt=table_com, per_cobertura=True)}%""")
                    except IndexError:
                        st_metric(label="**Habitatges acabats**", value="No disponible")          
                with center:
                    try:
                        st_metric(label="**Habitatges acabats plurifamiliars**", value=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Habitatges acabats plurifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Habitatges acabats plurifamiliars", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges acabats plurifamiliars**", value="No disponible")
                with right:
                    try:
                        st_metric(label="**Habitatges acabats unifamiliars**", value=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Habitatges acabats unifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Habitatges acabats unifamiliars", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges acabats unifamiliars**", value="No disponible")
            selected_columns_ini = [col for col in table_com.columns.tolist() if col.startswith("Habitatges iniciats ")]
            selected_columns_fin = [col for col in table_com.columns.tolist() if col.startswith("Habitatges acabats ")]
            selected_columns_aux = ["Habitatges iniciats", "Habitatges acabats"]
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_com, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_com, 2008), f"{selected_index}_{selected_com}.xlsx"),
                taula_bloc(lambda: table_year(table_com_y, 2014, rounded=False).to_html(), table_year(table_com_y, 2008, rounded=False), f"{selected_index}_{selected_com}_anual.xlsx"),
            ])
            grafics_en_pestanyes("prod_comarques", [
                ("Evolució", lambda: st_plotly_chart(line_plotly(table_com[selected_columns_aux], selected_columns_aux, "Evolució trimestral de la producció d'habitatges", "Nombre d'habitatges"), use_container_width=True, responsive=True), lambda: st_plotly_chart(bar_plotly(table_com_y[selected_columns_aux], selected_columns_aux, "Evolució anual de la producció d'habitatges", "Nombre d'habitatges", 2005), use_container_width=True, responsive=True)),
                ("Per tipologia",
                 lambda: _tipologia_web(DT_terr, selected_com, table_com, selected_columns_ini, "iniviv", "2011T1", max_year),
                 lambda: _tipologia_web(DT_terr, selected_com, table_com, selected_columns_fin, "finviv", "2011T1", max_year)),
                ("Per superfície",
                 lambda: _superficie_web(DT_terr, selected_com, table_com, table_com_pluri, "pluri", max_year),
                 lambda: _superficie_web(DT_terr, selected_com, table_com, table_com_uni, "uni", max_year)),
            ])
        if selected_index=="Compravendes":
            min_year=2014
            st.subheader(f"COMPRAVENDES D'HABITATGE A LA COMARCA: {selected_com.upper()}")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_com = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], selected_com), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"])
            table_com_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], selected_com), min_year, annual_upper_bound(f"trvivt_{selected_com}"),["Any","Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"])
            with targetes_agrupades():
                left, center, right = st.columns((1,1,1))
                with left:
                    try:
                        st_metric(label="**Compravendes d'habitatge total**", value=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Compravendes d'habitatge total", "level"):,.0f}""", delta=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Compravendes d'habitatge total", "var")}%""")
                    except IndexError:
                        st_metric(label="**Compravendes d'habitatge total**", value="No disponible")
                
                with center:
                    try:
                        st_metric(label="**Compravendes d'habitatge de segona mà**", value=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Compravendes d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Compravendes d'habitatge de segona mà", "var")}%""")
                    except IndexError:
                        st_metric(label="**Compravendes d'habitatge de segona mà**", value="No disponible")
                with right:
                    try:
                        st_metric(label="**Compravendes d'habitatge nou**", value=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Compravendes d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Compravendes d'habitatge nou", "var")}%""") 
                    except IndexError:
                        st_metric(label="**Compravendes d'habitatge nou**", value="No disponible")
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_com, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_com, 2014), f"{selected_index}_{selected_com}.xlsx"),
                taula_bloc(lambda: table_year(table_com_y, 2014, rounded=False).to_html(), table_year(table_com_y, 2014, rounded=False), f"{selected_index}_{selected_com}_anual.xlsx"),
            ])
            left_col, right_col = st.columns((1,1))
            with left_col:
                st_plotly_chart(line_plotly(table_com, table_com.columns.tolist(), "Evolució trimestral de les compravendes d'habitatge per tipologia", "Nombre de compravendes"), use_container_width=True, responsive=True)
            with right_col:
                st_plotly_chart(bar_plotly(table_com_y, table_com.columns.tolist(), "Evolució anual de les compravendes d'habitatge per tipologia", "Nombre de compravendes", 2005), use_container_width=True, responsive=True)
        if selected_index=="Preus":
            min_year=2014
            st.subheader(f"PREUS PER M\u00b2 CONSTRUÏT D'HABITATGE A LA COMARCA: {selected_com.upper()}")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_com = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["prvivt_", "prvivs_", "prvivn_"], selected_com), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"])
            table_com_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"] + concatenate_lists(["prvivt_", "prvivs_", "prvivn_"], selected_com), min_year, annual_upper_bound(f"prvivt_{selected_com}"),["Any","Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"])
            with targetes_agrupades():
                left, center, right = st.columns((1,1,1))
                with left:
                    try:
                        st_metric(label="**Preu d'habitatge total** (€/m\u00b2)", value=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Preu d'habitatge total", "level"):,.0f}""", delta=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Preu d'habitatge total", "var")}%""")
                    except IndexError:
                        st_metric(label="**Preu d'habitatge total** (€/m\u00b2)", value="No disponible")

                with center:
                    try:
                        st_metric(label="**Preu d'habitatge de segona mà** (€/m\u00b2)", value=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Preu d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Preu d'habitatge de segona mà", "var")}%""")
                    except IndexError:
                        st_metric(label="**Preu d'habitatge de segona mà** (€/m\u00b2)", value="No disponible")
                with right:
                    try:
                        st_metric(label="**Preu d'habitatge nou** (€/m\u00b2)", value=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Preu d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Preu d'habitatge nou", "var")}%""") 
                    except IndexError:
                        st_metric(label="**Preu d'habitatge nou** (€/m\u00b2)", value="No disponible")
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_com, TAULES_PANTALLA_ANY_INICI,True, False).to_html(), table_trim(table_com, 2014, True, False), f"{selected_index}_{selected_com}.xlsx"),
                taula_bloc(lambda: table_year(table_com_y, 2014, True, False).to_html(), table_year(table_com_y, 2014, True, False), f"{selected_index}_{selected_com}_anual.xlsx"),
            ])
            left_col, right_col = st.columns((1,1))
            with left_col:
                st_plotly_chart(line_plotly(table_com, table_com.columns.tolist(), "Evolució trimestral dels preus per m\u00b2 construït per tipologia d'habitatge", "€/m\u00b2 construït", "Trimestre"), use_container_width=True, responsive=True)
            with right_col:
                st_plotly_chart(bar_plotly(table_com_y, table_com.columns.tolist(), "Evolució anual dels preus per m\u00b2 construït per tipologia d'habitatge", "€/m\u00b2 construït", 2005), use_container_width=True, responsive=True)
        if selected_index=="Superfície":
            min_year=2014
            st.subheader(f"SUPERFÍCIE EN M\u00b2 CONSTRUÏTS D'HABITATGE A LA COMARCA: {selected_com.upper()}")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_com = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["supert_", "supers_", "supern_"], selected_com), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Superfície mitjana total", "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana d'habitatge nou"])
            table_com_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"] + concatenate_lists(["supert_", "supers_", "supern_"], selected_com), min_year, annual_upper_bound(f"supert_{selected_com}"),["Any","Superfície mitjana total", "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana d'habitatge nou"])
            with targetes_agrupades():
                left, center, right = st.columns((1,1,1))
                with left:
                    try:
                        st_metric(label="**Superfície mitjana** (m\u00b2)", value=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Superfície mitjana total", "level"):,.0f}""", delta=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Superfície mitjana total", "var")}%""")
                    except IndexError:
                        st_metric(label="**Superfície mitjana** (m\u00b2)", value="No disponible")
                with center:
                    try:
                        st_metric(label="**Superfície d'habitatges de segona mà** (m\u00b2)", value=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Superfície mitjana d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Superfície mitjana d'habitatge de segona mà", "var")}%""")
                    except IndexError:
                        st_metric(label="**Superfície d'habitatges de segona mà** (m\u00b2)", value="No disponible")
                with right:
                    try:
                        st_metric(label="**Superfície d'habitatges nous** (m\u00b2)", value=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Superfície mitjana d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_com_y, table_com, str(selected_year_n), "Superfície mitjana d'habitatge nou", "var")}%""") 
                    except IndexError:
                        st_metric(label="**Superfície d'habitatges nous** (m\u00b2)", value="No disponible")
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_com, TAULES_PANTALLA_ANY_INICI, True, False).to_html(), table_trim(table_com, 2014, True, False), f"{selected_index}_{selected_com}.xlsx"),
                taula_bloc(lambda: table_year(table_com_y, 2014, True, False).to_html(), table_year(table_com_y, 2014, True, False), f"{selected_index}_{selected_com}_anual.xlsx"),
            ])

            left_col, right_col = st.columns((1,1))
            with left_col:
                st_plotly_chart(line_plotly(table_com, table_com.columns.tolist(), "Evolució trimestral de la superfície mitjana per tipologia d'habitatge", "m\u00b2 construït"), use_container_width=True, responsive=True)
            with right_col:
                st_plotly_chart(bar_plotly(table_com_y, table_com.columns.tolist(), "Evolució anual de la superfície mitjana per tipologia d'habitatge", "m\u00b2 construït", 2005), use_container_width=True, responsive=True)
    if selected_type=="Lloguer" and not comarca_comparativa_on:
        min_year=2014
        st.subheader(f"MERCAT DE LLOGUER A LA COMARCA: {selected_com.upper()}")
        st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
        table_province = tidy_Catalunya(DT_terr, ["Fecha"] + concatenate_lists(["trvivalq_", "pmvivalq_"], selected_com), f"{str(min_year)}-01-01", max_trim_lloguer,["Data", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"])
        table_province_y = tidy_Catalunya_anual(DT_terr_y, ["Fecha"]  + concatenate_lists(["trvivalq_", "pmvivalq_"], selected_com), min_year, annual_upper_bound(f"trvivalq_{selected_com}"),["Any","Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"])
        with targetes_agrupades():
            left_col, right_col = st.columns((1,1))
            with left_col:
                try:
                    st_metric(label="**Nombre de contractes de lloguer**", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Nombre de contractes de lloguer", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Nombre de contractes de lloguer", "var")}%""")
                except IndexError:
                    st_metric(label="**Nombre de contractes de lloguer**", value="No disponible")
            with right_col:
                try:
                    st_metric(label="**Rendes mitjanes de lloguer** (€/mes)", value=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Rendes mitjanes de lloguer", "level"):,.0f}""", delta=f"""{indicator_year(table_province_y, table_province, str(selected_year_n), "Rendes mitjanes de lloguer", "var")}%""")
                except IndexError:
                    st_metric(label="**Rendes mitjanes de lloguer** (€/mes)", value="No disponible")
        st.markdown("")
        st.markdown("")
        # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
        mostra_bloc_taules([
            taula_bloc(lambda: table_trim(table_province, TAULES_PANTALLA_ANY_INICI, rounded=True).to_html(), table_trim(table_province, 2014, rounded=True), f"{selected_type}_{selected_com}.xlsx"),
            taula_bloc(lambda: table_year(table_province_y, 2014, rounded=True).to_html(), table_year(table_province_y, 2014, rounded=True), f"{selected_type}_{selected_com}_anual.xlsx"),
        ])
        left_col, right_col = st.columns((1,1))
        with left_col:
            st_plotly_chart(line_plotly(table_province, ["Rendes mitjanes de lloguer"], "Evolució trimestral de les rendes mitjanes de lloguer", "€/mes"), use_container_width=True, responsive=True)
            st_plotly_chart(line_plotly(table_province, ["Nombre de contractes de lloguer"], "Evolució trimestral del nombre de contractes de lloguer", "Nombre de contractes"), use_container_width=True, responsive=True)
        with right_col:
            st_plotly_chart(bar_plotly(table_province_y, ["Rendes mitjanes de lloguer"], "Evolució anual de les rendes mitjanes de lloguer", "€/mes", 2005), use_container_width=True, responsive=True)
            st_plotly_chart(bar_plotly(table_province_y, ["Nombre de contractes de lloguer"], "Evolució anual del nombre de contractes de lloguer", "Nombre de contractes", 2005), use_container_width=True, responsive=True)
if selected == "Comarques":
    mostra_font(FONTS_INDICADORS["Territori"].get(selected_type))

# Capitals de comarca (codi INE del municipi), una per comarca llevat del Vallès Occidental, que en té dues (Sabadell i Terrassa).
# Es fa servir al botó «Afegir les capitals de comarca» de la comparativa entre municipis. Només hi entren els municipis que
# tenen dades (ADD == "SI"): Sort, el Pont de Suert, Falset i Gandesa no hi són perquè tenen menys de 5.000 habitants.
CAPITALS_COMARCA_CODIS = {
    43161,  # Alt Camp: Valls
    17066,  # Alt Empordà: Figueres
    8305,   # Alt Penedès: Vilafranca del Penedès
    25203,  # Alt Urgell: la Seu d'Urgell
    25173,  # Alta Ribagorça: el Pont de Suert
    8102,   # Anoia: Igualada
    8113,   # Bages: Manresa
    43123,  # Baix Camp: Reus
    43155,  # Baix Ebre: Tortosa
    17022,  # Baix Empordà: la Bisbal d'Empordà
    8211,   # Baix Llobregat: Sant Feliu de Llobregat
    43163,  # Baix Penedès: el Vendrell
    8019,   # Barcelonès: Barcelona
    8022,   # Berguedà: Berga
    17141,  # Cerdanya: Puigcerdà
    43086,  # Conca de Barberà: Montblanc
    8307,   # Garraf: Vilanova i la Geltrú
    25058,  # Garrigues: les Borges Blanques
    17114,  # Garrotxa: Olot
    17079,  # Gironès: Girona
    8121,   # Maresme: Mataró
    8138,   # Moianès: Moià
    43014,  # Montsià: Amposta
    25040,  # Noguera: Balaguer
    8298,   # Osona: Vic
    25234,  # Pallars Jussà: Tremp
    25209,  # Pallars Sobirà: Sort
    25137,  # Pla d'Urgell: Mollerussa
    17015,  # Pla de l'Estany: Banyoles
    43055,  # Priorat: Falset
    43093,  # Ribera d'Ebre: Móra d'Ebre
    17147,  # Ripollès: Ripoll
    25072,  # Segarra: Cervera
    25120,  # Segrià: Lleida
    17180,  # Selva: Santa Coloma de Farners
    25207,  # Solsonès: Solsona
    43148,  # Tarragonès: Tarragona
    43064,  # Terra Alta: Gandesa
    25217,  # Urgell: Tàrrega
    25243,  # Val d'Aran: Vielha e Mijaran
    8187,   # Vallès Occidental: Sabadell
    8279,   # Vallès Occidental: Terrassa
    8096,   # Vallès Oriental: Granollers
}


def _mun_comparativa_afegeix_capitals():
    """Botó «Afegir les capitals de comarca» (comparativa entre municipis): la selecció passa a ser les capitals de comarca amb
    dades de la província triada al filtre. Es fa amb un callback perquè també cal posar el filtre de comarca a «(Totes)» (si no,
    el desplegable només oferiria els municipis d'una comarca i descartaria les capitals de les altres) i això no es pot fer
    un cop dibuixats els desplegables."""
    prov = st.session_state.get("mun_comparativa_filter_prov", "(Totes)")
    capitals = maestro_mun[(maestro_mun["ADD"] == "SI") & (maestro_mun["Província"] == prov) & maestro_mun["Codi"].isin(CAPITALS_COMARCA_CODIS)]
    st.session_state["mun_comparativa_filter_com"] = "(Totes)"
    st.session_state["mun_comparativa_multiselect"] = sorted(capitals["Municipi"].unique().tolist())[:15]


if selected=="Municipis":
    fila_n1, panell = barra_seleccio()
    selected_type, selected_index = tipus_triat("municipis", _NAV_MUNICIPIS)
    # Mode comparativa exclusiu (vegeu Províncies i àmbits): sense filtres ni fitxa individual mentre l'interruptor és encès.
    _mun_comp = selected_type == "Venda" and bool(st.session_state.get("mun_comparativa_toggle", False))
    with panell:
        if _mun_comp:
            selected_mun = st.session_state.get("_mem_municipis_selector_municipi", "Barcelona")
            selected_index = None
        else:
            selected_mun = selectbox_amb_memoria("Municipi", maestro_mun[maestro_mun["ADD"]=="SI"]["Municipi"].unique().tolist(), "municipis_selector_municipi", "Barcelona", cerca=True, format_func=nom_natural, label_visibility="collapsed")
            selected_type, selected_index = tria_indicador("municipis", _NAV_MUNICIPIS)
            if selected_type in ("Venda", "Lloguer"):
                available_years, index_year = year_selector_options(f"iniviv_{selected_mun}", df_quarterly=DT_mun, df_annual=DT_mun_y)
                selected_year_n = selector_any("municipis_any", available_years, available_years.index(index_year), etiqueta=False)
    with fila_n1:
        if selected_type=="Venda":
            st.markdown('<div class="comparativa-toggle-anchor"></div>', unsafe_allow_html=True)
            mun_comparativa_on = st.toggle("📊 Comparativa", key="mun_comparativa_toggle")
    tanca_panell_indicador(fila_n1)
    if selected_type=="Venda":
        if mun_comparativa_on:
            _mun_add = maestro_mun[maestro_mun["ADD"] == "SI"]
            comp_mun_col1, comp_mun_col2, comp_mun_col3, comp_mun_col4 = st.columns((1, 1, 1, 1))
            with comp_mun_col1:
                ancora_cerca()
                comp_mun_filter_prov = st.selectbox(
                    "Filtra per província (opcional, per acotar la llista de municipis):",
                    ["(Totes)"] + sorted(_mun_add["Província"].unique().tolist()), key="mun_comparativa_filter_prov",
                )
            _mun_pool = _mun_add if comp_mun_filter_prov == "(Totes)" else _mun_add[_mun_add["Província"] == comp_mun_filter_prov]
            with comp_mun_col2:
                ancora_cerca()
                comp_mun_filter_com = st.selectbox(
                    "Filtra per comarca (opcional, per acotar la llista de municipis):",
                    ["(Totes)"] + sorted(_mun_pool["Comarca"].unique().tolist()), key="mun_comparativa_filter_com",
                )
            if comp_mun_filter_com != "(Totes)":
                _mun_pool = _mun_pool[_mun_pool["Comarca"] == comp_mun_filter_com]
            municipis_opcions = sorted(_mun_pool["Municipi"].unique().tolist())
            with comp_mun_col3:
                st.markdown('<div style="height:28px"></div>', unsafe_allow_html=True)
                if st.button("Afegir tots els municipis de la comarca", key="mun_comparativa_add_all", disabled=(comp_mun_filter_com == "(Totes)"), use_container_width=True):
                    st.session_state["mun_comparativa_multiselect"] = municipis_opcions[:15]
                    if len(municipis_opcions) > 15:
                        st.warning(f"La comarca té {len(municipis_opcions)} municipis: només se n'han afegit els 15 primers.")
            with comp_mun_col4:
                st.markdown('<div style="height:28px"></div>', unsafe_allow_html=True)
                st.button("Afegir les capitals de comarca", key="mun_comparativa_add_capitals", disabled=(comp_mun_filter_prov == "(Totes)"),
                          on_click=_mun_comparativa_afegeix_capitals, use_container_width=True,
                          help="Selecciona les capitals de comarca de la província triada (les que tenen dades).")
            ancora_cerca()
            comp_mun_locations = multiselect_amb_memoria(
                "**Selecciona municipis a comparar:**", municipis_opcions,
                "mun_comparativa_multiselect", [selected_mun], format_func=nom_natural, max_selections=15,
            )
            if len(comp_mun_locations) < 2:
                st.info("Selecciona com a mínim 2 municipis per veure la comparativa.")
            else:
                comparativa_panell("mun", comp_mun_locations, "municipis", "municipi", df_quarterly=DT_mun, df_annual=DT_mun_y)
        if selected_index=="Producció":
            min_year=2008
            st.subheader(f"PRODUCCIÓ D'HABITATGES A {nom_natural(selected_mun).upper()}")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_mun = tidy_Catalunya(DT_mun, ["Fecha"] + concatenate_lists(["iniviv_","iniviv_uni_", "iniviv_pluri_","finviv_","finviv_uni_", "finviv_pluri_"], selected_mun), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Habitatges iniciats","Habitatges iniciats unifamiliars", "Habitatges iniciats plurifamiliars", "Habitatges acabats", "Habitatges acabats unifamiliars", "Habitatges acabats plurifamiliars"])
            table_mun_y = tidy_Catalunya_anual(DT_mun_y, ["Fecha"] + concatenate_lists(["iniviv_","iniviv_uni_", "iniviv_pluri_", "calprovgene_", "finviv_","finviv_uni_", "finviv_pluri_", "caldefgene_"], selected_mun), min_year, annual_upper_bound(f"iniviv_{selected_mun}", df_annual=DT_mun_y, df_quarterly=DT_mun),["Any","Habitatges iniciats","Habitatges iniciats unifamiliars", "Habitatges iniciats plurifamiliars", "Qualificacions provisionals d'HPO", "Habitatges acabats", "Habitatges acabats unifamiliars", "Habitatges acabats plurifamiliars", "Qualificacions definitives d'HPO"])
            table_mun_pluri = _tidy_produccio_web(DT_mun, ["Fecha"] + concatenate_lists(["iniviv_pluri_50m2_","iniviv_pluri_5175m2_", "iniviv_pluri_76100m2_","iniviv_pluri_101125m2_", "iniviv_pluri_126150m2_", "iniviv_pluri_150m2_"], selected_mun), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Plurifamiliar fins a 50m2","Plurifamiliar entre 51m2 i 75 m2", "Plurifamiliar entre 76m2 i 100m2","Plurifamiliar entre 101m2 i 125m2", "Plurifamiliar entre 126m2 i 150m2", "Plurifamiliar de més de 150m2"])
            table_mun_uni = _tidy_produccio_web(DT_mun, ["Fecha"] + concatenate_lists(["iniviv_uni_50m2_","iniviv_uni_5175m2_", "iniviv_uni_76100m2_","iniviv_uni_101125m2_", "iniviv_uni_126150m2_", "iniviv_uni_150m2_"], selected_mun), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Unifamiliar fins a 50m2","Unifamiliar entre 51m2 i 75 m2", "Unifamiliar entre 76m2 i 100m2","Unifamiliar entre 101m2 i 125m2", "Unifamiliar entre 126m2 i 150m2", "Unifamiliar de més de 150m2"])
            with targetes_agrupades():
                left, center, right = st.columns((1,1,1))
                with left:
                    try:
                        st_metric(label="**Habitatges iniciats**", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Habitatges iniciats", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Habitatges iniciats", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges iniciats**", value="No disponible")
                with center:
                    try:
                        st_metric(label="**Habitatges iniciats plurifamiliars**", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Habitatges iniciats plurifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Habitatges iniciats plurifamiliars", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges iniciats plurifamiliars**", value="No disponible")
                with right:
                    try:
                        st_metric(label="**Habitatges iniciats unifamiliars**", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Habitatges iniciats unifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Habitatges iniciats unifamiliars", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges iniciats unifamiliars**", value="No disponible")
                left, center, right = st.columns((1,1,1))
                with left:
                    try:
                        st_metric(label="**Habitatges acabats**", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Habitatges acabats", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Habitatges acabats", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges acabats**", value="No disponible")
                with center:
                    try:
                        st_metric(label="**Habitatges acabats plurifamiliars**", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Habitatges acabats plurifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Habitatges acabats plurifamiliars", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges acabats plurifamiliars**", value="No disponible")
                with right:
                    try:
                        st_metric(label="**Habitatges acabats unifamiliars**", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Habitatges acabats unifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Habitatges acabats unifamiliars", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges acabats unifamiliars**", value="No disponible")
            selected_columns_ini = [col for col in table_mun.columns.tolist() if col.startswith("Habitatges iniciats ")]
            selected_columns_fin = [col for col in table_mun.columns.tolist() if col.startswith("Habitatges acabats ")]
            selected_columns_aux = ["Habitatges iniciats", "Habitatges acabats"]
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_mun, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_mun, 2008), f"{selected_index}_{selected_mun}.xlsx"),
                taula_bloc(lambda: table_year(table_mun_y, 2014, rounded=False).to_html(), table_year(table_mun_y, 2008, rounded=False), f"{selected_index}_{selected_mun}_anual.xlsx"),
            ])
            grafics_en_pestanyes("prod_municipis", [
                ("Evolució", lambda: st_plotly_chart(line_plotly(table_mun[selected_columns_aux], selected_columns_aux, "Evolució trimestral de la producció d'habitatges", "Nombre d'habitatges"), use_container_width=True, responsive=True), lambda: st_plotly_chart(bar_plotly(table_mun_y[selected_columns_aux], selected_columns_aux, "Evolució anual de la producció d'habitatges", "Nombre d'habitatges", 2005), use_container_width=True, responsive=True)),
                ("Per tipologia",
                 lambda: _tipologia_web(DT_mun, selected_mun, table_mun, selected_columns_ini, "iniviv", "2011T1", max_year),
                 lambda: _tipologia_web(DT_mun, selected_mun, table_mun, selected_columns_fin, "finviv", "2011T1", max_year)),
                ("Per superfície",
                 lambda: _superficie_web(DT_mun, selected_mun, table_mun, table_mun_pluri, "pluri", max_year),
                 lambda: _superficie_web(DT_mun, selected_mun, table_mun, table_mun_uni, "uni", max_year)),
            ])
        if selected_index=="Compravendes":
            min_year=2014
            st.subheader(f"COMPRAVENDES D'HABITATGE A {nom_natural(selected_mun).upper()}")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_mun = tidy_Catalunya(DT_mun, ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], selected_mun), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"])
            table_mun_y = tidy_Catalunya_anual(DT_mun_y, ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], selected_mun), min_year, annual_upper_bound(f"trvivt_{selected_mun}", df_annual=DT_mun_y, df_quarterly=DT_mun),["Any","Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"])
            with targetes_agrupades():
                left, center, right = st.columns((1,1,1))
                with left:
                    try:
                        st_metric(label="**Compravendes d'habitatge total**", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Compravendes d'habitatge total", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Compravendes d'habitatge total", "var")}%""")
                    except IndexError:
                        st_metric(label="**Compravendes d'habitatge total**", value="No disponible")
                with center:
                    try:
                        st_metric(label="**Compravendes d'habitatge de segona mà**", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Compravendes d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Compravendes d'habitatge de segona mà", "var")}%""")
                    except IndexError:
                        st_metric(label="**Compravendes d'habitatge de segona mà**", value="No disponible") 
                with right:
                    try:
                        st_metric(label="**Compravendes d'habitatge nou**", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Compravendes d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Compravendes d'habitatge nou", "var")}%""") 
                    except IndexError:
                        st_metric(label="**Compravendes d'habitatge nou**", value="No disponible") 
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_mun, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_mun, 2014), f"{selected_index}_{selected_mun}.xlsx"),
                taula_bloc(lambda: table_year(table_mun_y, 2014, rounded=False).to_html(), table_year(table_mun_y, 2014, rounded=False), f"{selected_index}_{selected_mun}_anual.xlsx"),
            ])
            left_col, right_col = st.columns((1,1))
            with left_col:
                st_plotly_chart(line_plotly(table_mun, table_mun.columns.tolist(), "Evolució trimestral de les compravendes d'habitatge per tipologia", "Nombre de compravendes"), use_container_width=True, responsive=True)
            with right_col:
                st_plotly_chart(bar_plotly(table_mun_y, table_mun.columns.tolist(), "Evolució anual de les compravendes d'habitatge per tipologia", "Nombre de compravendes", 2005), use_container_width=True, responsive=True)
            # Només Barcelona: la font (Agència de l'Habitatge de Catalunya) publica aquests
            # desglossaments per Catalunya, les províncies i la ciutat de Barcelona, però no per
            # a la resta de municipis. A DT_terr la ciutat es diu "Barcelona ciutat".
            if selected_mun == "Barcelona":
                mostra_compravendes_desglossament("Barcelona ciutat", "Barcelona", selected_year_n, "Barcelona_ciutat")
        if selected_index=="Preus":
            min_year=2014
            st.subheader(f"PREUS PER M\u00b2 CONSTRUÏT D'HABITATGE A {nom_natural(selected_mun).upper()}")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_mun = tidy_Catalunya(DT_mun, ["Fecha"] + concatenate_lists(["prvivt_", "prvivs_", "prvivn_"], selected_mun), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"])
            table_mun = table_mun.replace(0, np.nan)
            table_mun_y = preus_anuals_font(DT_mun_y, DT_mun, selected_mun, table_mun.columns.tolist(), min_year)
            with targetes_agrupades():
                left, center, right = st.columns((1,1,1))
                with left:
                    try:
                        st_metric(label="**Preu d'habitatge total** (€/m\u00b2 construït)", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Preu d'habitatge total", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Preu d'habitatge total", "var")}%""")
                    except IndexError:
                        st_metric(label="**Preu d'habitatge total** (€/m\u00b2 construït)", value="No disponible") 
                with center:
                    try:
                        st_metric(label="**Preu d'habitatge de segona mà** (€/m\u00b2 construït)", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Preu d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Preu d'habitatge de segona mà", "var")}%""")
                    except IndexError:
                        st_metric(label="**Preu d'habitatge de segona mà** (€/m\u00b2 construït)", value="No disponible") 
                with right:
                    try:
                        st_metric(label="**Preu d'habitatge nou** (€/m\u00b2 construït)", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Preu d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Preu d'habitatge nou", "var")}%""") 
                    except IndexError:
                        st_metric(label="**Preu d'habitatge nou** (€/m\u00b2 construït)", value="No disponible") 
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_mun, TAULES_PANTALLA_ANY_INICI, True, False).to_html(), table_trim(table_mun, 2014, True, False), f"{selected_index}_{selected_mun}.xlsx"),
                taula_bloc(lambda: table_year(table_mun_y, 2014, True, False).to_html(), table_year(table_mun_y, 2014, True, False), f"{selected_index}_{selected_mun}_anual.xlsx"),
            ])
            left_col, right_col = st.columns((1,1))
            with left_col:
                st_plotly_chart(line_plotly(table_mun, table_mun.columns.tolist(), "Evolució trimestral dels preus per m\u00b2 construït per tipologia d'habitatge", "€/m\u00b2 construït", "Trimestre", True), use_container_width=True, responsive=True)
            with right_col:
                st_plotly_chart(bar_plotly(table_mun_y, table_mun.columns.tolist(), "Evolució anual dels preus per m\u00b2 construït per tipologia d'habitatge", "€/m\u00b2 construït", 2005), use_container_width=True, responsive=True)
            mostra_font(_FONT_AGENCIA)
            try:
                tabla_estudi_oferta = table_mun_oferta(selected_mun, ATLAS_ANY - 1, ATLAS_ANY)
                # Municipis sense habitatges a l'Estudi d'Oferta: no es pinta el bloc (abans sortia una taula buida).
                if not tabla_estudi_oferta.empty and (tabla_estudi_oferta != "").to_numpy().any():
                    st.subheader("Estudi d'Oferta de Nova Construcció (APCE). Municipi de " + selected_mun.split(',')[0].strip())
                    st.markdown(tabla_estudi_oferta.to_html(), unsafe_allow_html=True)
                    mostra_font(_FONT_OFERTA)
                    st.markdown(
                        """
                        <div style="text-align: center; margin-top: 10px; margin-bottom: 10px;">
                            <a href="https://estudi-oferta.apcebcn.cat/" 
                            class="button" 
                            target="_blank" 
                            rel="noopener noreferrer">
                            Accedir a l'Estudi d'Oferta
                            </a>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
            except Exception:
                pass
        if selected_index=="Superfície":
            min_year=2014
            st.subheader(f"SUPERFÍCIE EN M\u00b2 CONSTRUÏTS D'HABITATGE A {nom_natural(selected_mun).upper()}")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_mun = tidy_Catalunya(DT_mun, ["Fecha"] + concatenate_lists(["supert_", "supers_", "supern_"], selected_mun), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Superfície mitjana total", "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana d'habitatge nou"])
            table_mun_y = tidy_Catalunya_anual(DT_mun_y, ["Fecha"] + concatenate_lists(["supert_", "supers_", "supern_"], selected_mun), min_year, annual_upper_bound(f"supert_{selected_mun}", df_annual=DT_mun_y, df_quarterly=DT_mun),["Any","Superfície mitjana total", "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana d'habitatge nou"])
            with targetes_agrupades():
                left, center, right = st.columns((1,1,1))
                with left:
                    try:
                        st_metric(label="**Superfície mitjana** (m\u00b2)", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Superfície mitjana total", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Superfície mitjana total", "var")}%""")
                    except IndexError:
                        st_metric(label="**Superfície mitjana** (m\u00b2)", value="No disponible")
                with center:
                    try:
                        st_metric(label="**Superfície d'habitatges de segona mà** (m\u00b2)", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Superfície mitjana d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Superfície mitjana d'habitatge de segona mà", "var")}%""")
                    except IndexError:
                        st_metric(label="**Superfície d'habitatges de segona mà** (m\u00b2)", value="No disponible")
                with right:
                    try:
                        st_metric(label="**Superfície d'habitatges nous** (m\u00b2)", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Superfície mitjana d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Superfície mitjana d'habitatge nou", "var")}%""")
                    except IndexError:
                        st_metric(label="**Superfície d'habitatges nous** (m\u00b2)", value="No disponible")
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_mun, TAULES_PANTALLA_ANY_INICI, True, False).to_html(), table_trim(table_mun, 2014, True, False), f"{selected_index}_{selected_mun}.xlsx"),
                taula_bloc(lambda: table_year(table_mun_y, 2014, True, False).to_html(), table_year(table_mun_y, 2014, True, False), f"{selected_index}_{selected_mun}_anual.xlsx"),
            ])
            left_col, right_col = st.columns((1,1))
            with left_col:
                st_plotly_chart(line_plotly(table_mun, table_mun.columns.tolist(), "Evolució trimestral de la superfície mitjana per tipologia d'habitatge", "m\u00b2 construït", "Trimestre", True), use_container_width=True, responsive=True)
            with right_col:
                st_plotly_chart(bar_plotly(table_mun_y, table_mun.columns.tolist(), "Evolució anual de la superfície mitjana per tipologia d'habitatge", "m\u00b2 construït", 2005), use_container_width=True, responsive=True)
    if selected_type=="Lloguer":
        min_year=2014
        st.subheader(f"MERCAT DE LLOGUER A {nom_natural(selected_mun).upper()}")
        st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
        table_mun = tidy_Catalunya(DT_mun, ["Fecha"] + concatenate_lists(["trvivalq_", "pmvivalq_"], selected_mun), f"{str(min_year)}-01-01", max_trim_lloguer,["Data", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"])
        table_mun_y = tidy_Catalunya_anual(DT_mun_y, ["Fecha"] + concatenate_lists(["trvivalq_", "pmvivalq_"], selected_mun), min_year, annual_upper_bound(f"trvivalq_{selected_mun}", df_annual=DT_mun_y, df_quarterly=DT_mun),["Any", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"])
        with targetes_agrupades():
            left_col, right_col = st.columns((1,1))
            with left_col:
                try:
                    st_metric(label="**Nombre de contractes de lloguer**", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Nombre de contractes de lloguer", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Nombre de contractes de lloguer", "var")}%""")
                except IndexError:
                    st_metric(label="**Nombre de contractes de lloguer**", value="No disponible")
            with right_col:
                try:
                    st_metric(label="**Rendes mitjanes de lloguer** (€/mes)", value=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Rendes mitjanes de lloguer", "level"):,.0f}""", delta=f"""{indicator_year(table_mun_y, table_mun, str(selected_year_n), "Rendes mitjanes de lloguer", "var")}%""")
                except IndexError:
                    st_metric(label="**Rendes mitjanes de lloguer** (€/mes)", value="No disponible")
                    st.markdown("")
        st.markdown("")
        # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
        mostra_bloc_taules([
            taula_bloc(lambda: table_trim(table_mun, TAULES_PANTALLA_ANY_INICI, rounded=True).to_html(), table_trim(table_mun, 2014, rounded=True), f"{selected_type}_{selected_mun}.xlsx"),
            taula_bloc(lambda: table_year(table_mun_y, 2014, rounded=True).to_html(), table_year(table_mun_y, 2014, rounded=True), f"{selected_type}_{selected_mun}_anual.xlsx"),
        ])
        left_col, right_col = st.columns((1,1))
        with left_col:
            st_plotly_chart(line_plotly(table_mun, ["Rendes mitjanes de lloguer"], "Evolució trimestral de les rendes mitjanes de lloguer", "€/mes", "Trimestre", True), use_container_width=True, responsive=True)
            st_plotly_chart(line_plotly(table_mun, ["Nombre de contractes de lloguer"], "Evolució trimestral del nombre de contractes de lloguer", "Nombre de contractes"), use_container_width=True, responsive=True)
        with right_col:
            st_plotly_chart(bar_plotly(table_mun_y, ["Rendes mitjanes de lloguer"], "Evolució anual de les rendes mitjanes de lloguer", "€/mes", 2005), use_container_width=True, responsive=True)
            st_plotly_chart(bar_plotly(table_mun_y, ["Nombre de contractes de lloguer"],  "Evolució anual del nombre de contractes de lloguer", "Nombre de contractes", 2005), use_container_width=True, responsive=True)

    if selected_type=="Altres indicadors":
        st.markdown('<div class="any-linia">DEMOGRAFIA</div>', unsafe_allow_html=True)
        years_mun = detect_and_coerce_years(df_mun_idescat)
        years_pe  = detect_and_coerce_years(df_pob_ine)
        YEARS = sorted(set(years_mun + years_pe), reverse=True)  # orden descendente global

        df_mun_idescat = add_last_cols(df_mun_idescat, YEARS)
        df_pob_ine  = add_last_cols(df_pob_ine, YEARS)

        nombre_variables = NOMBRE_VARIABLES_IDESCAT
        df_mun_idescat["variable_sin_municipi"] = df_mun_idescat["variable"].str.replace(f"_{selected_mun}$", "", regex=True)
        df_mun_idescat["nombre_largo"] = df_mun_idescat["variable_sin_municipi"].map(nombre_variables)
        sel = (
            df_mun_idescat[df_mun_idescat["variable"].astype(str).str.endswith("_"+selected_mun, na=False)]
            .sort_values("variable")
        )


        # DT_indicadors_demanda_potencial.json no porta cap variable de població
        # total ni bins fins d'edat (només pob2535_/pob3544_ ja pre-sumats) -> el
        # total de població es pren de DT_mun_y["poptottine_"], ja carregat des de
        # DT_simple.json i amb cobertura més àmplia (2008-2025) que el nou JSON.
        POP_COL = f"poptottine_{selected_mun}"
        AGE2534_VAR = f"pob2535_{selected_mun}"
        AGE3544_VAR = f"pob3544_{selected_mun}"

        # Población total y crecimiento
        pop_df = DT_mun_y.loc[:, ["Fecha", POP_COL]].dropna().sort_values("Fecha") if POP_COL in DT_mun_y.columns else DT_mun_y.iloc[0:0]
        if not pop_df.empty:
            pop_year = str(int(pop_df["Fecha"].iloc[-1]))
            pop_val = float(pop_df[POP_COL].iloc[-1])
        else:
            pop_year, pop_val = None, np.nan
        if len(pop_df) >= 2:
            prev_pop_year = str(int(pop_df["Fecha"].iloc[-2]))
            pop_prev = float(pop_df[POP_COL].iloc[-2])
        else:
            prev_pop_year, pop_prev = None, np.nan
        creix = (pop_val/pop_prev - 1)*100 if pd.notnull(pop_val) and pd.notnull(pop_prev) and pop_prev>0 else np.nan

        # Estructura por edades (ja pre-sumada al nou JSON; mateix denominador de població)
        # Només els anys amb població total: la d'edats pot arribar un any abans (p. ex. el 2026) i el percentatge sortiria buit.
        anys_pob = [y for y in YEARS if pd.notnull(get_year_val_wide(DT_mun_y, POP_COL, y))]
        age2534_year, p2534 = latest_year_value(df_pob_ine, [AGE2534_VAR], anys_pob)
        den2534 = get_year_val_wide(DT_mun_y, POP_COL, age2534_year)
        pct2534 = (p2534/den2534*100) if pd.notnull(p2534) and pd.notnull(den2534) and den2534>0 else np.nan

        age3544_year, p3544 = latest_year_value(df_pob_ine, [AGE3544_VAR], anys_pob)
        den3544 = get_year_val_wide(DT_mun_y, POP_COL, age3544_year)
        pct3544 = (p3544/den3544*100) if pd.notnull(p3544) and pd.notnull(den3544) and den3544>0 else np.nan

        # Nacimientos y matrimonios (año propio y mismo denominador)
        naix_year, naix_val = latest_year_value(df_mun_idescat, [f"Naixements_Total_{selected_mun}"], YEARS)
        naix_pop = get_year_val_wide(DT_mun_y, POP_COL, naix_year)
        naix_pct = (naix_val/naix_pop*100) if pd.notnull(naix_val) and pd.notnull(naix_pop) and naix_pop>0 else np.nan

        matr_year, matr_val = latest_year_value(df_mun_idescat, [f"Matrimonis_Total_{selected_mun}"], YEARS)
        matr_pop = get_year_val_wide(DT_mun_y, POP_COL, matr_year)
        matr_pct = (matr_val/matr_pop*100) if pd.notnull(matr_val) and pd.notnull(matr_pop) and matr_pop>0 else np.nan

        subset_tamaño_mun = censo_2021[censo_2021["Municipi"] == selected_mun][["1", "2", "3", "4", "5 o més"]]
        subset_tamaño_mun_aux = subset_tamaño_mun.T.reset_index()
        subset_tamaño_mun_aux.columns = ["Tamany", "Llars"]
        with targetes_agrupades(PANELLS["demografia_municipi"]):
            st_metric("Grandària de la llar més freqüent (2021)", value=censo_2021[censo_2021["Municipi"]==selected_mun]["Tamaño_hogar_frecuente"].values[0])
            st_metric("Proporció de població nacional (2021)", value=f"""{100 - censo_2021[censo_2021["Municipi"]==selected_mun]["Perc_extranjera"].values[0]:.1f}%""")
            st_metric(label=f"Població total ({pop_year})", value=fmt_int(pop_val))
            st_metric(label=f"Població 25–34 anys (% sobre total) ({age2534_year})", value=fmt_pct(pct2534))
            _st_metric_pick(sel, "Nombre de naixements")
            _st_metric_pick(sel, "Nombre de matrimonis")
            st_metric("Grandària mitjana de la llar (2021)", value=f"""{round(censo_2021[censo_2021["Municipi"]==selected_mun]["Tamaño medio del hogar"].values[0],2)}""")
            st_metric("Proporció de població estrangera (2021)", value=f"""{round(censo_2021[censo_2021["Municipi"]==selected_mun]["Perc_extranjera"].values[0],1)}%""")
            st_metric("Proporció de població amb educació superior (2021)", value=f"""{round(censo_2021[censo_2021["Municipi"]==selected_mun]["Porc_Edu_superior"].values[0],1)}%""")
            st_metric(label=f"Població 35–44 anys (% sobre total) ({age3544_year})", value=fmt_pct(pct3544))
            st_metric(label=f"Naixements sobre població ({naix_year})", value=fmt_pct(naix_pct))
            st_metric(label=f"Matrimonis sobre població ({matr_year})", value=fmt_pct(matr_pct))
        if f"poptottine_{selected_mun}" in DT_mun_y.columns and not DT_mun_y[f"poptottine_{selected_mun}"].isna().all():
            st_plotly_chart(
                line_plotly_pob(
                    DT_mun_y[["Fecha", f"poptottine_{selected_mun}"]],
                    f"poptottine_{selected_mun}",
                    f"Evolució anual de la població a {selected_mun}",
                    "Habitants"
                ),
                use_container_width=True
            )
        st.markdown("<div class='any-linia'>ECONOMIA, RENDA I ALTRES</div>", unsafe_allow_html=True)
        with targetes_agrupades(PANELLS["economia"]):
            _rn_col = "rentanetahogar_" + selected_mun
            _rn_data = rentaneta_mun[["Año", _rn_col]].dropna() if _rn_col in rentaneta_mun.columns else rentaneta_mun.iloc[0:0]
            if not _rn_data.empty:
                st_metric(f"Renda neta per llar ({int(_rn_data['Año'].values[-1])})", value=f"""{_rn_data[_rn_col].values[-1]:,.0f}""")
            else:
                st_metric("Renda neta per llar", value="No disponible")
            _st_metric_pick(sel, "Base imposable mitjana de l’IRPF (€)")
            _st_metric_pick(sel, "Nombre de pensionistes")
            _st_metric_pick(sel, "Parc total de vehicles")
            _ibi_col = "IBI_quota_" + selected_mun
            _ibi_data = idescat_muns[["Any", _ibi_col]].dropna() if _ibi_col in idescat_muns.columns else idescat_muns.iloc[0:0]
            if not _ibi_data.empty:
                st_metric(f"Quota íntegra de l'Impost sobre Béns Immobles (IBI) ({_ibi_data['Any'].values[0]})", value=f"""{_ibi_data[_ibi_col].values[0]:,.0f}""")
            else:
                st_metric("Quota íntegra de l'Impost sobre Béns Immobles (IBI)", value="No disponible")
            _st_metric_pick(sel, "Residus municipals per càpita (kg/hab/dia)")
        left, right = st.columns((1,1))
        with left:
            # Mateix control que a la targeta: sense la columna, el gràfic petaria i la resta de la pàgina no es pintaria.
            if _rn_col in rentaneta_mun.columns:
                st_plotly_chart(bar_plotly_demografia(rentaneta_mun.rename(columns={"Año":"Any", _rn_col: "Renda neta per llar"}).set_index("Any"), ["Renda neta per llar"], "Evolució anual de la renda mitjana neta", "€", 2015), use_container_width=True, responsive=True)
        with right:
            st_plotly_chart(donut_plotly_demografia(subset_tamaño_mun_aux,["Tamany", "Llars"], "Distribució del nombre de membres per llar", "Llars"), use_container_width=True, responsive=True)
        st.markdown("<div class='any-linia'>CARACTERÍSTIQUES DEL PARC D'HABITATGE (2021)</div>", unsafe_allow_html=True)
        with targetes_agrupades(PANELLS["parc"]):
            st_metric("Proporció d'habitatges en propietat", value=f"""{round(censo_2021[censo_2021["Municipi"]==selected_mun]["Perc_propiedad"].values[0],1)}%""")
            st_metric("Proporció d'habitatges principals", value=f"""{round(100 - censo_2021[censo_2021["Municipi"]==selected_mun]["Perc_noprincipales_y"].values[0],1)}%""")
            st_metric("Edat mitjana dels habitatges", value=f"""{round(censo_2021[censo_2021["Municipi"]==selected_mun]["Edad media"].values[0],1)}""")
            st_metric("Proporció d'habitatges en lloguer", value=f"""{round(censo_2021[censo_2021["Municipi"]==selected_mun]["Perc_alquiler"].values[0], 1)}%""")
            st_metric("Proporció d'habitatges no principals", value=f"""{round(censo_2021[censo_2021["Municipi"]==selected_mun]["Perc_noprincipales_y"].values[0],1)}%""")
            st_metric("Superfície mitjana dels habitatges", value=f"""{round(censo_2021[censo_2021["Municipi"]==selected_mun]["Superficie media"].values[0],1)}""")
        st.markdown("<div class='any-linia'>MERCAT LABORAL</div>", unsafe_allow_html=True)
        with targetes_agrupades(PANELLS["treball_municipi"]):
            _st_metric_pick(sel, "Afiliats a la Seguretat Social – Agricultura")
            _st_metric_pick(sel, "Afiliats a la Seguretat Social – Construcció")
            _st_metric_pick(sel, "Població activa")
            _st_metric_pick(sel, "Població inactiva")
            _st_metric_pick(sel, "Afiliats a la Seguretat Social – Indústria")
            _st_metric_pick(sel, "Afiliats a la Seguretat Social – Serveis")
            _st_metric_pick(sel, "Afiliats a la Seguretat Social – Total")
            _st_metric_pick(sel, "Atur registrat – Total")
            _st_metric_pick(sel, "Població ocupada")
            _st_metric_pick(sel, "Població desocupada")

    # "Fitxa de demanda potencial": fitxes HTML autocontingudes de la versió remasteritzada
    # (212 municipis, Resources/fitxes_demanda/<codi INE>.html), amb els colors de la web
    # (adapta_fitxa_demanda) i una introducció que en dona el context.
    if selected_type=="Fitxa de demanda potencial":
        _html_fitxa = carrega_fitxa_demanda(selected_mun)
        if _html_fitxa:
            mostra_intro_fitxa_demanda()
            mostra_fitxa_demanda(_html_fitxa)
        else:
            st.info(f"No hi ha fitxa de demanda potencial per a {selected_mun}: l'estudi analitza 212 municipis de més de 5.000 habitants.")
if selected == "Municipis":
    # Venda > Preus ja porta les seves dues línies (preus i taula d'oferta) enmig de la pantalla.
    if not (selected_type == "Venda" and selected_index == "Preus"):
        mostra_font(FONTS_INDICADORS["Municipis"].get(selected_type) or FONTS_INDICADORS["Territori"].get(selected_type))

if selected=="Districtes de Barcelona":
    fila_n1, panell = barra_seleccio()
    selected_type, selected_index = tipus_triat("districtes", _NAV_DISTRICTES)
    # Mode comparativa exclusiu (vegeu Províncies i àmbits): sense filtres ni fitxa individual mentre l'interruptor és encès.
    _dis_comp = selected_type == "Venda" and bool(st.session_state.get("dis_comparativa_toggle", False))
    _dis_opcions = maestro_dis["Districte"].unique().tolist()
    with panell:
        if _dis_comp:
            selected_dis = st.session_state.get("_mem_districtes_selector_districte", _dis_opcions[0])
            selected_index = None
        else:
            selected_dis = selectbox_amb_memoria("Districte", _dis_opcions, "districtes_selector_districte", _dis_opcions[0], cerca=True, label_visibility="collapsed")
            selected_type, selected_index = tria_indicador("districtes", _NAV_DISTRICTES)
            if selected_type in ("Venda", "Lloguer"):
                available_years, index_year = year_selector_options(f"iniviv_{selected_dis}", df_quarterly=DT_dis, df_annual=DT_dis_y)
                selected_year_n = selector_any("districtes_any", available_years, available_years.index(index_year), etiqueta=False)
    with fila_n1:
        if selected_type=="Venda":
            st.markdown('<div class="comparativa-toggle-anchor"></div>', unsafe_allow_html=True)
            dis_comparativa_on = st.toggle("📊 Comparativa", key="dis_comparativa_toggle")
    tanca_panell_indicador(fila_n1)
    if selected_type=="Venda":
        if dis_comparativa_on:
            totes_districtes = sorted(maestro_dis["Districte"].unique().tolist())
            comp_dis_col1, comp_dis_col2 = st.columns((2, 1))
            with comp_dis_col2:
                st.markdown('<div style="height:28px"></div>', unsafe_allow_html=True)
                if st.button("Afegir tots els districtes", key="dis_comparativa_add_all"):
                    st.session_state["dis_comparativa_multiselect"] = totes_districtes
            with comp_dis_col1:
                ancora_cerca()
                comp_dis_locations = multiselect_amb_memoria(
                    "**Selecciona districtes a comparar:**", totes_districtes,
                    "dis_comparativa_multiselect", [selected_dis], max_selections=15,
                )
            if len(comp_dis_locations) < 2:
                st.info("Selecciona com a mínim 2 districtes per veure la comparativa.")
            else:
                comparativa_panell("dis", comp_dis_locations, "districtes", "districte", df_quarterly=DT_dis, df_annual=DT_dis_y,
                                   hpo=False, min_year_prod=2011, caption_prod="Els districtes de Barcelona no tenen desglossament de qualificacions d'HPO.")
        if selected_index=="Producció":
            min_year=2011
            st.subheader(f"PRODUCCIÓ D'HABITATGES A {selected_dis.upper()}")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_dis = tidy_Catalunya(DT_dis, ["Fecha"] + concatenate_lists(["iniviv_","iniviv_uni_", "iniviv_pluri_","finviv_","finviv_uni_", "finviv_pluri_"], selected_dis), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Habitatges iniciats","Habitatges iniciats unifamiliars", "Habitatges iniciats plurifamiliars", "Habitatges acabats", "Habitatges acabats unifamiliars", "Habitatges acabats plurifamiliars"])
            table_dis_y = tidy_Catalunya_anual(DT_dis_y, ["Fecha"] + concatenate_lists(["iniviv_","iniviv_uni_", "iniviv_pluri_","finviv_","finviv_uni_", "finviv_pluri_"], selected_dis), min_year, annual_upper_bound(f"iniviv_{selected_dis}", df_annual=DT_dis_y, df_quarterly=DT_dis),["Any","Habitatges iniciats","Habitatges iniciats unifamiliars", "Habitatges iniciats plurifamiliars", "Habitatges acabats", "Habitatges acabats unifamiliars", "Habitatges acabats plurifamiliars"])
            # table_dis_pluri = tidy_Catalunya(DT_dis, ["Fecha"] + concatenate_lists(["iniviv_pluri_50m2_","iniviv_pluri_5175m2_", "iniviv_pluri_76100m2_","iniviv_pluri_101125m2_", "iniviv_pluri_126150m2_", "iniviv_pluri_150m2_"], selected_dis), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Plurifamiliar fins a 50m2","Plurifamiliar entre 51m2 i 75 m2", "Plurifamiliar entre 76m2 i 100m2","Plurifamiliar entre 101m2 i 125m2", "Plurifamiliar entre 126m2 i 150m2", "Plurifamiliar de més de 150m2"])
            # table_dis_uni = tidy_Catalunya(DT_dis, ["Fecha"] + concatenate_lists(["iniviv_uni_50m2_","iniviv_uni_5175m2_", "iniviv_uni_76100m2_","iniviv_uni_101125m2_", "iniviv_uni_126150m2_", "iniviv_uni_150m2_"], selected_dis), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Unifamiliar fins a 50m2","Unifamiliar entre 51m2 i 75 m2", "Unifamiliar entre 76m2 i 100m2","Unifamiliar entre 101m2 i 125m2", "Unifamiliar entre 126m2 i 150m2", "Unifamiliar de més de 150m2"])
            with targetes_agrupades():
                left, center, right = st.columns((1,1,1))
                with left:
                    try:
                        st_metric(label="**Habitatges iniciats**", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Habitatges iniciats", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Habitatges iniciats", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges iniciats**", value="No disponible")
                with center:
                    try:
                        st_metric(label="**Habitatges iniciats plurifamiliars**", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Habitatges iniciats plurifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Habitatges iniciats plurifamiliars", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges iniciats plurifamiliars**", value="No disponible")
                with right:
                    try:
                        st_metric(label="**Habitatges iniciats unifamiliars**", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Habitatges iniciats unifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Habitatges iniciats unifamiliars", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges iniciats unifamiliars**", value="No disponible")
                with left:
                    try:
                        st_metric(label="**Habitatges acabats**", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Habitatges acabats", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Habitatges acabats", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges acabats**", value="No disponible")
                with center:
                    try:
                        st_metric(label="**Habitatges acabats plurifamiliars**", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Habitatges acabats plurifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Habitatges acabats plurifamiliars", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges acabats plurifamiliars**", value="No disponible")           
                with right:
                    try:
                        st_metric(label="**Habitatges acabats unifamiliars**", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Habitatges acabats unifamiliars", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Habitatges acabats unifamiliars", "var")}%""")
                    except IndexError:
                        st_metric(label="**Habitatges acabats unifamiliars**", value="No disponible")
            selected_columns_ini = [col for col in table_dis.columns.tolist() if col.startswith("Habitatges iniciats ")]
            selected_columns_fin = [col for col in table_dis.columns.tolist() if col.startswith("Habitatges acabats ")]
            selected_columns_aux = ["Habitatges iniciats", "Habitatges acabats"]
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_dis, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_dis, 2014), f"{selected_index}_{selected_dis}.xlsx"),
                taula_bloc(lambda: table_year(table_dis_y, 2014, rounded=False).to_html(), table_year(table_dis_y, 2014, rounded=False), f"{selected_index}_{selected_dis}_anual.xlsx"),
            ])
            grafics_en_pestanyes("prod_districtes", [
                ("Evolució", lambda: st_plotly_chart(line_plotly(table_dis[selected_columns_aux], selected_columns_aux, "Evolució trimestral de la producció d'habitatges", "Nombre d'habitatges"), use_container_width=True, responsive=True), lambda: st_plotly_chart(bar_plotly(table_dis_y[selected_columns_aux], selected_columns_aux, "Evolució anual de la producció d'habitatges", "Nombre d'habitatges", 2005), use_container_width=True, responsive=True)),
                ("Per tipologia", lambda: st_plotly_chart(area_plotly(table_dis[selected_columns_ini], selected_columns_ini, "Habitatges iniciats per tipologia", "Habitatges iniciats", "2011T1"), use_container_width=True, responsive=True), lambda: st_plotly_chart(area_plotly(table_dis[selected_columns_fin], selected_columns_fin, "Habitatges acabats per tipologia", "Habitatges acabats", "2011T1"), use_container_width=True, responsive=True)),
            ])
        if selected_index=="Compravendes":
            min_year=2014
            st.subheader(f"COMPRAVENDES D'HABITATGE A {selected_dis.upper()}")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_dis = tidy_Catalunya(DT_dis, ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], selected_dis), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"])
            table_dis_y = tidy_Catalunya_anual(DT_dis_y, ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], selected_dis), min_year, annual_upper_bound(f"trvivt_{selected_dis}", df_annual=DT_dis_y, df_quarterly=DT_dis),["Any","Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"])
            with targetes_agrupades():
                left, center, right = st.columns((1,1,1))
                with left:
                    try:
                        st_metric(label="**Compravendes d'habitatge total**", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Compravendes d'habitatge total", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Compravendes d'habitatge total", "var")}%""")
                    except IndexError:
                        st_metric(label="**Compravendes d'habitatge total**", value="No disponible")
                with center:
                    try:
                        st_metric(label="**Compravendes d'habitatge de segona mà**", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Compravendes d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Compravendes d'habitatge de segona mà", "var")}%""")
                    except IndexError:
                        st_metric(label="**Compravendes d'habitatge total**", value="No disponible")
                with right:
                    try:
                        st_metric(label="**Compravendes d'habitatge nou**", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Compravendes d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Compravendes d'habitatge nou", "var")}%""")
                    except IndexError:
                        st_metric(label="**Compravendes d'habitatge total**", value="No disponible")
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_dis, TAULES_PANTALLA_ANY_INICI).to_html(), table_trim(table_dis, 2017), f"{selected_index}_{selected_dis}.xlsx"),
                taula_bloc(lambda: table_year(table_dis_y, 2017, rounded=False).to_html(), table_year(table_dis_y, 2017, rounded=False), f"{selected_index}_{selected_dis}_anual.xlsx"),
            ])
            left_col, right_col = st.columns((1,1))
            with left_col:
                st_plotly_chart(line_plotly(table_dis.iloc[12:,:], table_dis.columns.tolist(), "Evolució trimestral de les compravendes d'habitatge per tipologia", "Nombre de compravendes"), use_container_width=True, responsive=True)
            with right_col:
                st_plotly_chart(bar_plotly(table_dis_y, table_dis_y.columns.tolist(), "Evolució anual de les compravendes d'habitatge per tipologia", "Nombre de compravendes", 2017), use_container_width=True, responsive=True)
        if selected_index=="Preus":
            min_year=2014
            st.subheader(f"PREUS PER M\u00b2 CONSTRUÏTS D'HABITATGE A {selected_dis.upper()}")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_dis = tidy_Catalunya(DT_dis, ["Fecha"] + concatenate_lists(["prvivt_", "prvivs_", "prvivn_"], selected_dis), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"])
            table_dis_y = tidy_Catalunya_anual(DT_dis_y, ["Fecha"] + concatenate_lists(["prvivt_", "prvivs_", "prvivn_"], selected_dis), min_year, annual_upper_bound(f"prvivt_{selected_dis}", df_annual=DT_dis_y, df_quarterly=DT_dis),["Any","Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"])
            with targetes_agrupades():
                left, center, right = st.columns((1,1,1))
                with left:
                    try:
                        st_metric(label="**Preu d'habitatge total** (€/m\u00b2)", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Preu d'habitatge total", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Preu d'habitatge total", "var")}%""")
                    except IndexError:
                        st_metric(label="**Preu d'habitatge total** (€/m\u00b2)", value="No disponible")
                with center:
                    try:
                        st_metric(label="**Preu d'habitatge de segona mà** (€/m\u00b2)", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Preu d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Preu d'habitatge de segona mà", "var")}%""")
                    except IndexError:
                        st_metric(label="**Preu d'habitatge de segona mà** (€/m\u00b2)", value="No disponible")
                with right:
                    try:
                        st_metric(label="**Preu d'habitatge nou** (€/m\u00b2)", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Preu d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Preu d'habitatge nou", "var")}%""") 
                    except IndexError:
                        st_metric(label="**Preu d'habitatge nou** (€/m\u00b2)", value="No disponible")  
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_dis, TAULES_PANTALLA_ANY_INICI, True, False).to_html(), table_trim(table_dis, 2017, True, False), f"{selected_index}_{selected_dis}.xlsx"),
                taula_bloc(lambda: table_year(table_dis_y, 2017, True, False).to_html(), table_year(table_dis_y, 2017, True, False), f"{selected_index}_{selected_dis}_anual.xlsx"),
            ])
            left_col, right_col = st.columns((1,1))
            with left_col:
                st_plotly_chart(line_plotly(table_dis.iloc[12:,:], table_dis.columns.tolist(), "Evolució trimestral dels preus per m\u00b2 construït per tipologia d'habitatge", "€/m\u00b2 construït", "Trimestre",True), use_container_width=True, responsive=True)
            with right_col:
                st_plotly_chart(bar_plotly(table_dis_y, table_dis.columns.tolist(), "Evolució anual dels preus per m\u00b2 construït per tipologia d'habitatge", "€/m\u00b2 construït", 2017), use_container_width=True, responsive=True)
        if selected_index=="Superfície":
            min_year=2014
            st.subheader(f"SUPERFÍCIE EN M\u00b2 CONSTRUÏTS D'HABITATGE A {selected_dis.upper()}")
            st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
            table_dis = tidy_Catalunya(DT_dis, ["Fecha"] + concatenate_lists(["supert_", "supers_", "supern_"], selected_dis), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Superfície mitjana total", "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana d'habitatge nou"])
            table_dis_y = tidy_Catalunya_anual(DT_dis_y, ["Fecha"] + concatenate_lists(["supert_", "supers_", "supern_"], selected_dis), min_year, annual_upper_bound(f"supert_{selected_dis}", df_annual=DT_dis_y, df_quarterly=DT_dis),["Any","Superfície mitjana total", "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana d'habitatge nou"])
            with targetes_agrupades():
                left, center, right = st.columns((1,1,1))
                with left:
                    try:
                        st_metric(label="**Superfície mitjana** (m\u00b2)", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Superfície mitjana total", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Superfície mitjana total", "var")}%""")
                    except IndexError:
                        st_metric(label="**Superfície mitjana** (m\u00b2)", value="No disponible")  
                with center:
                    try:
                        st_metric(label="**Superfície d'habitatges de segona mà** (m\u00b2)", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Superfície mitjana d'habitatge de segona mà", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Superfície mitjana d'habitatge de segona mà", "var")}%""")
                    except IndexError:
                        st_metric(label="**Superfície d'habitatges de segona mà** (m\u00b2)", value="No disponible")  
                with right:
                    try:
                        st_metric(label="**Superfície d'habitatges nous** (m\u00b2)", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Superfície mitjana d'habitatge nou", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Superfície mitjana d'habitatge nou", "var")}%""")
                    except IndexError:
                        st_metric(label="**Superfície d'habitatges nous** (m\u00b2)", value="No disponible")  
            st.markdown("")
            st.markdown("")
            # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
            mostra_bloc_taules([
                taula_bloc(lambda: table_trim(table_dis, TAULES_PANTALLA_ANY_INICI, True, False).to_html(), table_trim(table_dis, 2017, True, False), f"{selected_index}_{selected_dis}.xlsx"),
                taula_bloc(lambda: table_year(table_dis_y, 2017, True, False).to_html(), table_year(table_dis_y, 2017, True, False), f"{selected_index}_{selected_dis}_anual.xlsx"),
            ])
            left_col, right_col = st.columns((1,1))
            with left_col:
                st_plotly_chart(line_plotly(table_dis.iloc[12:,:], table_dis.columns.tolist(), "Evolució trimestral de la superfície mitjana per tipologia d'habitatge", "m\u00b2 construït", "Trimestre", True), use_container_width=True, responsive=True)
            with right_col:
                st_plotly_chart(bar_plotly(table_dis_y, table_dis.columns.tolist(), "Evolució anual de la superfície mitjana per tipologia d'habitatge", "m\u00b2 construït", 2017), use_container_width=True, responsive=True)
    if selected_type=="Lloguer":
        st.subheader(f"MERCAT DE LLOGUER A {selected_dis.upper()}")
        st.markdown(f'<div class="any-linia">ANY {selected_year_n}</div>', unsafe_allow_html=True)
        min_year=2014
        table_dis = tidy_Catalunya(DT_dis, ["Fecha"] + concatenate_lists(["trvivalq_", "pmvivalq_"], selected_dis), f"{str(min_year)}-01-01", max_trim_lloguer,["Data", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"])
        table_dis_y = tidy_Catalunya_anual(DT_dis_y, ["Fecha"] + concatenate_lists(["trvivalq_", "pmvivalq_"], selected_dis), min_year, annual_upper_bound(f"trvivalq_{selected_dis}", df_annual=DT_dis_y, df_quarterly=DT_dis),["Any", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"])
        with targetes_agrupades():
            left_col, right_col = st.columns((1,1))
            with left_col:
                try:
                    st_metric(label="**Nombre de contractes de lloguer**", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Nombre de contractes de lloguer", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Nombre de contractes de lloguer", "var")}%""")
                except IndexError:
                    st_metric(label="**Nombre de contractes de lloguer**", value="No disponible")   
            with right_col:
                try:
                    st_metric(label="**Rendes mitjanes de lloguer** (€/mes)", value=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Rendes mitjanes de lloguer", "level"):,.0f}""", delta=f"""{indicator_year(table_dis_y, table_dis, str(selected_year_n), "Rendes mitjanes de lloguer", "var")}%""")
                except IndexError:
                    st_metric(label="**Rendes mitjanes de lloguer** (€/mes)", value="No disponible")   
        st.markdown("")
        st.markdown("")
        # st.subheader("**DADES TRIMESTRALS MÉS RECENTS**")
        mostra_bloc_taules([
            taula_bloc(lambda: table_trim(table_dis, TAULES_PANTALLA_ANY_INICI, True).to_html(), table_trim(table_dis, 2014, True), f"{selected_type}_{selected_dis}.xlsx"),
            taula_bloc(lambda: table_year(table_dis_y, 2014, rounded=True).to_html(), table_year(table_dis_y, 2014, rounded=True), f"{selected_type}_{selected_dis}_anual.xlsx"),
        ])
        left_col, right_col = st.columns((1,1))
        with left_col:
            st_plotly_chart(line_plotly(table_dis, ["Rendes mitjanes de lloguer"], "Evolució trimestral de les rendes mitjanes de lloguer", "€/mes", "Trimestre", True), use_container_width=True, responsive=True)
            st_plotly_chart(line_plotly(table_dis, ["Nombre de contractes de lloguer"], "Evolució trimestral del nombre de contractes de lloguer", "Nombre de contractes"), use_container_width=True, responsive=True)
        with right_col:
            st_plotly_chart(bar_plotly(table_dis_y, ["Rendes mitjanes de lloguer"], "Evolució anual de les rendes mitjanes de lloguer", "€/mes", 2005), use_container_width=True, responsive=True)
            st_plotly_chart(bar_plotly(table_dis_y, ["Nombre de contractes de lloguer"],  "Evolució anual del nombre de contractes de lloguer", "Nombre de contractes", 2005), use_container_width=True, responsive=True)

    if selected_type=="Demografia i parc d'habitatge":
        st.markdown(f'<div class="any-linia">DEMOGRAFIA I RENDA (2021)</div>', unsafe_allow_html=True)
        subset_tamaño_dis = censo_2021_dis[censo_2021_dis["Distrito"] == selected_dis][["1", "2", "3", "4", "5 o més"]]
        subset_tamaño_dis_aux = subset_tamaño_dis.T.reset_index()
        subset_tamaño_dis_aux.columns = ["Tamany", "Llars"]
        max_column = subset_tamaño_dis.idxmax(axis=1).values[0]
        with targetes_agrupades(PANELLS["llars_districte"]):
            st_metric("Grandària de la llar més freqüent", value=max_column)
            st_metric("Proporció de població nacional", value=f"""{100 - censo_2021_dis[censo_2021_dis["Distrito"]==selected_dis]["Perc_extranjera"].values[0]*100:.1f}%""")
            st_metric("Renda neta per llar", value=f"""{(rentaneta_dis["rentahogar_" + selected_dis].values[-1]):,.0f}""")
            st_metric("Grandària mitjana de la llar", value=f"""{censo_2021_dis[censo_2021_dis["Distrito"]==selected_dis]["Tamaño medio del hogar"].values[0]}""")
            st_metric("Proporció de població estrangera", value=f"""{censo_2021_dis[censo_2021_dis["Distrito"]==selected_dis]["Perc_extranjera"].values[0]*100:.1f}%""")
            st_metric("Proporció de població amb educació superior", value=f"""{round(censo_2021_dis[censo_2021_dis["Distrito"]==selected_dis]["Perc_edusuperior"].values[0]*100,1)}%""")
        st.markdown("<div class='any-linia'>CARACTERÍSTIQUES DEL PARC D'HABITATGE (2021)</div>", unsafe_allow_html=True)
        with targetes_agrupades(PANELLS["parc"]):
            st_metric("Proporció d'habitatges en propietat", value=f"""{round(censo_2021_dis[censo_2021_dis["Distrito"]==selected_dis]["Perc_propiedad"].values[0],1)}%""")
            st_metric("Proporció d'habitatges principals", value=f"""{round(100 - censo_2021_dis[censo_2021_dis["Distrito"]==selected_dis]["Perc_noprincipales"].values[0],1)}%""")
            st_metric("Edat mitjana dels habitatges", value=f"""{round(censo_2021_dis[censo_2021_dis["Distrito"]==selected_dis]["Edad media"].values[0],1)}""")
            st_metric("Proporció d'habitatges en lloguer", value=f"""{round(censo_2021_dis[censo_2021_dis["Distrito"]==selected_dis]["Perc_alquiler"].values[0], 1)}%""")
            st_metric("Proporció d'habitatges no principals", value=f"""{round(censo_2021_dis[censo_2021_dis["Distrito"]==selected_dis]["Perc_noprincipales"].values[0],1)}%""")
            st_metric("Superfície mitjana dels habitatges", value=f"""{round(censo_2021_dis[censo_2021_dis["Distrito"]==selected_dis]["Superficie Media"].values[0],1)}""")
        left, right = st.columns((1,1))
        with left:
            st_plotly_chart(bar_plotly_demografia(rentaneta_dis.rename(columns={"Año":"Any", "rentahogar_" + selected_dis: "Renda neta per llar"}).set_index("Any"), ["Renda neta per llar"], "Evolució anual de la renda mitjana neta", "€", 2015), use_container_width=True, responsive=True)
        with right:
            st_plotly_chart(donut_plotly_demografia(subset_tamaño_dis_aux,["Tamany", "Llars"], "Distribució del nombre de membres per llar", "Llars"), use_container_width=True, responsive=True)

if selected == "Districtes de Barcelona":
    mostra_font(FONTS_INDICADORS["Districtes"].get(selected_type) or FONTS_INDICADORS["Territori"].get(selected_type))

# st.fragment: canviar l'indicador o l'any només torna a executar aquesta funció, i no
# les ~9.000 línies de l'script sencer com qualsevol altre clic de Streamlit.
@st.fragment
def seccio_mapa_interactiu():
    opcions = {
        "Habitatges iniciats": "iniviv_",
        "Habitatges acabats": "finviv_",
        "Compravendes d'obra nova": "trvivn_",
        "Compravendes de segona mà": "trvivs_",
        "Compravendes totals": "trvivt_",
        "Preu obra nova per m² construït": "prvivn_",
        "Preu segona mà per m² construït": "prvivs_",
        "Preu total per m² construït": "prvivt_",
        "Superfície mitjana total": "supert_",
        "Renda mitjana de lloguer": "pmvivalq_",
    }
    # Àmbit del mapa: Catalunya per municipis (947) o Espanya per províncies (50). A Espanya només
    # hi ha dada municipal de preus (257 municipis), no de producció ni de compravendes, així que
    # el mapa d'Espanya és provincial. Es tria amb botons (el radio ja s'estilitza com la resta de
    # menús) i cada àmbit té els seus propis selectors perquè no es trepitgin.
    fila_n1 = st.container()
    with fila_n1:
        st.markdown('<div class="sel-fila-anchor"></div>', unsafe_allow_html=True)
        ambit = st.radio("Àmbit del mapa", ["Catalunya", "Espanya"], horizontal=True, key="map_ambit", label_visibility="collapsed")
        fila_mapa = st.container()   # el panell: indicador i any
    dark = st.session_state.get("theme") == "dark"
    with fila_mapa:
        st.markdown('<div class="sel-fila-anchor filtres-anchor"></div>', unsafe_allow_html=True)
    if ambit == "Catalunya":
        with fila_mapa:
            label = st.selectbox("Indicador", list(opcions.keys()), key="map_indicador", label_visibility="collapsed")
            anys_mapa, index_year_mapa = year_selector_options("iniviv_Catalunya", df_quarterly=DT_terr, df_monthly=DT_monthly, df_annual=DT_terr_y, start_year=2015, nomes_tancats=True)
            any_mapa = selector_any("map_any", anys_mapa, anys_mapa.index(index_year_mapa), etiqueta=False)

        # Títol sota els selectors, com a la resta de seccions: indicador, nivell i any.
        st.subheader("MAPA PER MUNICIPI")
        st.markdown(f"<div class='any-linia'>{label} a l'any {any_mapa}</div>", unsafe_allow_html=True)
        var_prefix = opcions[label]
        map_df = tmp_map(DT_mun_y_all, shapefile_mun, maestro_mun, var_prefix, any_mapa, name_var_prefix=label)
        mostra_mapa_folium(html_mapa_municipis(map_df, var_prefix, any_mapa, label, dark))
        mostra_font(FONTS_INDICADORS["Mapa"].get(label, FONTS_INDICADORS["Territori"]["Venda"]))
    else:
        opcions_esp = PROV_ES_INDICADORS
        with fila_mapa:
            label = st.selectbox("Indicador", list(opcions_esp.keys()), key="map_indicador_esp", label_visibility="collapsed")
            anys_mapa, index_year_mapa = year_selector_options("iniviv_Nacional", df_quarterly=DT_terr, df_monthly=DT_monthly, df_annual=DT_terr_y, start_year=2015, nomes_tancats=True)
            any_mapa = selector_any("map_any_esp", anys_mapa, anys_mapa.index(index_year_mapa), etiqueta=False)

        st.subheader("MAPA PER PROVÍNCIA")
        st.markdown(f"<div class='any-linia'>{label} a l'any {any_mapa}</div>", unsafe_allow_html=True)
        var_prefix, font = opcions_esp[label]
        map_df = tmp_map_prov(DT_terr_y, shapefile_prov, var_prefix, any_mapa, name_var_prefix=label)
        if map_df["valor"].notna().sum() == 0:
            st.info(f"«{label}» encara no té dades provincials publicades per al {any_mapa}.")
        else:
            mostra_mapa_folium(html_mapa_municipis(map_df, var_prefix, any_mapa, label, dark, ambit="Espanya"))
            st.caption("Dades per província (50). Excloent Ceuta i Melilla.")
        mostra_font(font)

if selected=="Mapa interactiu":
    seccio_mapa_interactiu()

# ---- Franja de «generar informe» (només web): mapa del municipi triat, selector i botó, i una mostra de les pàgines ---------
_MAPA_INFORME_AMPLE = 300
INFORME_MOSTRA_PAGINES = ("Resources/informes/Mostra-informe_grafic.jpg", "Resources/informes/Mostra-informe_resum.jpg")


def _cami_svg(geom, marc, tolerancia, area_minima=2e-5):
    """Traçat SVG (només els contorns exteriors) d'una geometria, amb la projecció `marc` del mapa petit."""
    x0, y1, k, escala = marc[:4]
    geom = geom.simplify(tolerancia)
    trossos = []
    for part in getattr(geom, "geoms", [geom]):
        if part.is_empty or part.area < area_minima:
            continue
        punts = (f"{(x - x0) * k * escala:.1f} {(y1 - y) * escala:.1f}" for x, y in part.exterior.coords)
        trossos.append("M" + "L".join(punts) + "Z")
    return "".join(trossos)


@st.cache_data(show_spinner=False)
def _mapa_informe_base():
    """El que és comú a tots els municipis: la projecció, el contorn de Catalunya i els límits municipals."""
    contorn = shapely.union_all(shapely.buffer(shapefile_mun.geometry.values, 0.0008))
    k = math.cos(math.radians(41.7))
    x0, y0, x1, y1 = contorn.bounds
    escala = _MAPA_INFORME_AMPLE / ((x1 - x0) * k)
    marc = (x0, y1, k, escala, (y1 - y0) * escala)
    limits = "".join(_cami_svg(g, marc, 0.006) for g in shapefile_mun.geometry)
    return marc, _cami_svg(contorn, marc, 0.003), limits


@st.cache_data(show_spinner=False)
def mapa_informe_html(municipi):
    """Mapa petit de Catalunya amb el municipi triat (i la seva comarca) destacats."""
    marc, contorn, limits = _mapa_informe_base()
    fila = maestro_mun.loc[maestro_mun["Municipi"] == municipi].iloc[0]
    comarca = fila["Comarca"]

    def _unio(codis):
        geoms = shapefile_mun.loc[shapefile_mun["codiine"].isin(codis), "geometry"].values
        return shapely.union_all(shapely.buffer(geoms, 0.0008)) if len(geoms) else None

    geo_comarca = _unio(maestro_mun.loc[maestro_mun["Comarca"] == comarca, "Codi"].dropna().astype(int).tolist())
    geo_mun = _unio([int(fila["Codi"])])
    destacats = ""
    if geo_comarca is not None:
        destacats += f'<path d="{_cami_svg(geo_comarca, marc, 0.002)}" fill="#E3A94C" fill-opacity=".85"/>'
    if geo_mun is not None:
        centre = geo_mun.centroid
        cx, cy = (centre.x - marc[0]) * marc[2] * marc[3], (marc[1] - centre.y) * marc[3]
        destacats += (f'<path d="{_cami_svg(geo_mun, marc, 0.001, 0)}" fill="#C1571E"/>'
                      f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="19" fill="none" stroke="#C1571E" stroke-width="3.5"/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-14 -14 {_MAPA_INFORME_AMPLE + 28} {marc[4] + 28:.0f}" '
           f'width="{_MAPA_INFORME_AMPLE + 28}" height="{marc[4] + 28:.0f}">'
           f'<path d="{contorn}" fill="#C1571E" fill-opacity=".10"/>'
           f'<path d="{limits}" fill="none" stroke="#C1571E" stroke-opacity=".28" stroke-width=".6"/>'
           f'<path d="{contorn}" fill="none" stroke="#C1571E" stroke-width="2" stroke-linejoin="round"/>'
           f'{destacats}</svg>')
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode()
    return (f'<div class="if-mapa"><img src="{uri}" alt="Situació de {html.escape(municipi, quote=True)} a Catalunya">'
            f'<div class="if-lloc"><b>{html.escape(municipi)}</b> · {html.escape(str(comarca))}</div></div>')


@st.cache_data(show_spinner=False)
def pagines_informe_html(municipi):
    """Ventall de pàgines de l'informe: la portada es dibuixa amb el nom del municipi triat; les de darrere són de mostra."""
    def _uri(ruta, tipus):
        with open(ruta, "rb") as f:
            return f"data:{tipus};base64," + base64.b64encode(f.read()).decode()

    nom = html.escape(municipi.upper())
    mida_nom = 40 if len(municipi) <= 24 else 32
    portada = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 540" width="960" height="540" '
        'font-family="Arial, Helvetica, sans-serif" text-anchor="middle">'
        '<rect width="960" height="540" fill="#FDF9F2"/><rect width="960" height="11" fill="#2F4A38"/>'
        f'<image href="{_uri(LOGO_APCE_WEB, "image/png")}" x="330" y="62" width="300" height="150"/>'
        '<text x="480" y="288" font-size="42" font-weight="700" fill="#2F4A38">INFORME DE MERCAT RESIDENCIAL</text>'
        f'<text x="480" y="348" font-size="{mida_nom}" font-weight="700" fill="#C1571E">{nom}</text>'
        '<rect x="170" y="386" width="620" height="2" fill="#34231A" fill-opacity=".18"/>'
        '<text x="480" y="430" font-size="21" fill="#34231A">Elaborat per APCE Catalunya</text>'
        '<text x="480" y="470" font-size="19" fill="#C1571E">www.apcebcn.cat</text>'
        '<rect y="529" width="960" height="11" fill="#C1571E"/></svg>')
    portada = "data:image/svg+xml;base64," + base64.b64encode(portada.encode("utf-8")).decode()
    darrere = "".join(f'<img class="{classe}" src="{_uri(ruta, "image/jpeg")}" alt="">'
                      for classe, ruta in zip(("p3", "p2"), INFORME_MOSTRA_PAGINES) if os.path.exists(ruta))
    return f'<div class="if-pagines">{darrere}<img class="p1" src="{portada}" alt="Portada de l\'informe de {html.escape(municipi, quote=True)}"></div>'


if selected == "Informe de Mercat i Sectorial":
    # Una franja amb el mapa del municipi, el selector i el botó, i una mostra de les pàgines. Dos passos clars: "Generar" i, un
    # cop fet, la targeta "Informe llest" amb el botó de descàrrega, a tot l'ample sota la franja.
    franja = st.container(border=True)
    zona_informe = st.container()
    with franja:
        st.markdown('<div class="informe-franja-anchor"></div>', unsafe_allow_html=True)
        col_mapa, col_text, col_pagines = st.columns((1, 2.3, 1.2), vertical_alignment="center")
        with col_text:
            st.markdown('<div class="if-cap"><div class="if-titol">Informe de mercat residencial</div></div>', unsafe_allow_html=True)
            col_selector, col_boto = st.columns((1.3, 1), vertical_alignment="center")
            with col_selector:
                ancora_cerca()
                selected_mun = st.selectbox("Municipi", maestro_mun[maestro_mun["ADD"]=="SI"]["Municipi"].unique(), index= maestro_mun[maestro_mun["ADD"]=="SI"]["Municipi"].tolist().index("Barcelona"), key="informe_mercat_selector_municipi", label_visibility="collapsed")
            with col_boto:
                generar_informe = st.button("📄 Generar informe PDF", use_container_width=True)
            st.markdown('<div class="if-continguts">Producció · Compravendes · Preus · Lloguer · Superfície · Demografia</div>', unsafe_allow_html=True)
        with col_mapa:
            st.markdown(mapa_informe_html(selected_mun), unsafe_allow_html=True)
        with col_pagines:
            st.markdown(pagines_informe_html(selected_mun), unsafe_allow_html=True)
    with zona_informe:
        if generar_informe:
            with st.container():
                with st.spinner(f"Generant l'informe de {selected_mun}… pot trigar uns segons"):
                    min_year=2008
                    #Producció
                    table_mun_prod = tidy_Catalunya(DT_mun, ["Fecha"] + concatenate_lists(["iniviv_","iniviv_uni_", "iniviv_pluri_","finviv_","finviv_uni_", "finviv_pluri_"], selected_mun), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Habitatges iniciats","Habitatges iniciats unifamiliars", "Habitatges iniciats plurifamiliars", "Habitatges acabats", "Habitatges acabats unifamiliars", "Habitatges acabats plurifamiliars"])
                    table_mun_prod_y = tidy_Catalunya_anual(DT_mun_y, ["Fecha"] + concatenate_lists(["iniviv_","iniviv_uni_", "iniviv_pluri_", "calprovgene_", "finviv_","finviv_uni_", "finviv_pluri_", "caldefgene_"], selected_mun), min_year, annual_upper_bound(f"iniviv_{selected_mun}", df_annual=DT_mun_y, df_quarterly=DT_mun),["Any","Habitatges iniciats","Habitatges iniciats unifamiliars", "Habitatges iniciats plurifamiliars", "Qualificacions provisionals d'HPO", "Habitatges acabats", "Habitatges acabats unifamiliars", "Habitatges acabats plurifamiliars", "Qualificacions definitives d'HPO"])
                    table_mun_prod_pluri = tidy_Catalunya(DT_mun, ["Fecha"] + concatenate_lists(["iniviv_pluri_50m2_","iniviv_pluri_5175m2_", "iniviv_pluri_76100m2_","iniviv_pluri_101125m2_", "iniviv_pluri_126150m2_", "iniviv_pluri_150m2_"], selected_mun), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Plurifamiliar fins a 50m2","Plurifamiliar entre 51m2 i 75 m2", "Plurifamiliar entre 76m2 i 100m2","Plurifamiliar entre 101m2 i 125m2", "Plurifamiliar entre 126m2 i 150m2", "Plurifamiliar de més de 150m2"])
                    table_mun_prod_uni = tidy_Catalunya(DT_mun, ["Fecha"] + concatenate_lists(["iniviv_uni_50m2_","iniviv_uni_5175m2_", "iniviv_uni_76100m2_","iniviv_uni_101125m2_", "iniviv_uni_126150m2_", "iniviv_uni_150m2_"], selected_mun), f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",["Data", "Unifamiliar fins a 50m2","Unifamiliar entre 51m2 i 75 m2", "Unifamiliar entre 76m2 i 100m2","Unifamiliar entre 101m2 i 125m2", "Unifamiliar entre 126m2 i 150m2", "Unifamiliar de més de 150m2"])
                    selected_columns_ini = [col for col in table_mun_prod.columns.tolist() if col.startswith("Habitatges iniciats ")]
                    selected_columns_fin = [col for col in table_mun_prod.columns.tolist() if col.startswith("Habitatges acabats ")]
                    selected_columns_aux = ["Habitatges iniciats", "Habitatges acabats"]
                    # --- Compravendes ---
                    table_mun_tr = tidy_Catalunya(
                        DT_mun,
                        ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], selected_mun),
                        f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",
                        ["Data", "Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"]
                    )
                    table_mun_tr_y = tidy_Catalunya_anual(
                        DT_mun_y,
                        ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], selected_mun),
                        min_year, annual_upper_bound(f"trvivt_{selected_mun}", df_annual=DT_mun_y, df_quarterly=DT_mun),
                        ["Any","Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"]
                    )

                    # --- Preus (no sobreescribir table_mun) ---
                    table_mun_pr = tidy_Catalunya(
                        DT_mun,
                        ["Fecha"] + concatenate_lists(["prvivt_", "prvivs_", "prvivn_"], selected_mun),
                        f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",
                        ["Data", "Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"]
                    ).replace(0, np.nan)
                    table_mun_pr_y = preus_anuals_font(DT_mun_y, DT_mun, selected_mun, table_mun_pr.columns.tolist(), min_year)

                    # --- Superfície ---
                    table_mun_sup = tidy_Catalunya(
                        DT_mun,
                        ["Fecha"] + concatenate_lists(["supert_", "supers_", "supern_"], selected_mun),
                        f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",
                        ["Data", "Superfície mitjana total", "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana d'habitatge nou"]
                    )
                    table_mun_sup_y = tidy_Catalunya_anual(
                        DT_mun_y,
                        ["Fecha"] + concatenate_lists(["supert_", "supers_", "supern_"], selected_mun),
                        min_year, annual_upper_bound(f"supert_{selected_mun}", df_annual=DT_mun_y, df_quarterly=DT_mun),
                        ["Any","Superfície mitjana total", "Superfície mitjana d'habitatge de segona mà", "Superfície mitjana d'habitatge nou"]
                    )

                    # --- Lloguer ---
                    table_mun_llog = tidy_Catalunya(
                        DT_mun,
                        ["Fecha"] + concatenate_lists(["trvivalq_", "pmvivalq_"], selected_mun),
                        f"{str(min_year)}-01-01", max_trim_lloguer,
                        ["Data", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"]
                    )
                    table_mun_llog_y = tidy_Catalunya_anual(
                        DT_mun_y,
                        ["Fecha"] + concatenate_lists(["trvivalq_", "pmvivalq_"], selected_mun),
                        min_year, annual_upper_bound(f"trvivalq_{selected_mun}", df_annual=DT_mun_y, df_quarterly=DT_mun),
                        ["Any", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"]
                    )

                    def _taules_trimestrals_geo(df_q, geo):
                        """Les mateixes taules trimestrals que les del municipi (producció, compravendes,
                        preus i lloguer) per a una altra geografia. Serveixen per calcular l'any en curs
                        en viu a la comparativa territorial, igual que a les targetes del resum."""
                        prod_q = tidy_Catalunya(
                            df_q, ["Fecha"] + concatenate_lists(["iniviv_", "finviv_"], geo),
                            f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",
                            ["Data", "Habitatges iniciats", "Habitatges acabats"]
                        )
                        tr_q = tidy_Catalunya(
                            df_q, ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], geo),
                            f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",
                            ["Data", "Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"]
                        )
                        pr_q = tidy_Catalunya(
                            df_q, ["Fecha"] + concatenate_lists(["prvivt_", "prvivs_", "prvivn_"], geo),
                            f"{str(min_year)}-01-01", f"{str(max_year)}-12-31",
                            ["Data", "Preu d'habitatge total", "Preu d'habitatge de segona mà", "Preu d'habitatge nou"]
                        ).replace(0, np.nan)
                        llog_q = tidy_Catalunya(
                            df_q, ["Fecha"] + concatenate_lists(["trvivalq_", "pmvivalq_"], geo),
                            f"{str(min_year)}-01-01", max_trim_lloguer,
                            ["Data", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"]
                        )
                        return (prod_q, tr_q, pr_q, llog_q)

                    # --- Comparativa amb la província: la província es dedueix dels 2 primers
                    # dígits del codi INE del municipi (08/17/25/43), mateixa lògica que
                    # _oferta_nom_provincia() al bloc de l'Estudi d'Oferta. DT_terr/DT_terr_y
                    # són les mateixes taules que ja usa la pestanya "Províncies i àmbits".
                    _prov_names_by_code = {"08": "Barcelona", "17": "Girona", "25": "Lleida", "43": "Tarragona"}
                    _codi_sel = maestro_mun.loc[maestro_mun["Municipi"] == selected_mun, "Codi"]
                    selected_prov = (
                        _prov_names_by_code.get(str(int(_codi_sel.iloc[0])).zfill(5)[:2])
                        if not _codi_sel.empty and pd.notna(_codi_sel.iloc[0]) else None
                    )
                    table_prov_prod_y = table_prov_tr_y = table_prov_pr_y = table_prov_llog_y = table_prov_q = None
                    if selected_prov:
                        try:
                            table_prov_prod_y = tidy_Catalunya_anual(
                                DT_terr_y, ["Fecha"] + concatenate_lists(["iniviv_", "finviv_"], selected_prov),
                                min_year, annual_upper_bound(f"iniviv_{selected_prov}", df_annual=DT_terr_y, df_quarterly=DT_terr),
                                ["Any", "Habitatges iniciats", "Habitatges acabats"]
                            )
                            table_prov_tr_y = tidy_Catalunya_anual(
                                DT_terr_y, ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], selected_prov),
                                min_year, annual_upper_bound(f"trvivt_{selected_prov}", df_annual=DT_terr_y, df_quarterly=DT_terr),
                                ["Any", "Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"]
                            )
                            table_prov_pr_y = preus_anuals_font(DT_terr_y, DT_terr, selected_prov, table_mun_pr.columns.tolist(), min_year)
                            table_prov_llog_y = tidy_Catalunya_anual(
                                DT_terr_y, ["Fecha"] + concatenate_lists(["trvivalq_", "pmvivalq_"], selected_prov),
                                min_year, annual_upper_bound(f"trvivalq_{selected_prov}", df_annual=DT_terr_y, df_quarterly=DT_terr),
                                ["Any", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"]
                            )
                            table_prov_q = _taules_trimestrals_geo(DT_terr, selected_prov)
                        except Exception:
                            table_prov_prod_y = table_prov_tr_y = table_prov_pr_y = table_prov_llog_y = table_prov_q = None

                    # --- Comparativa amb la capital de província: a Catalunya la capital
                    # comparteix nom amb la província (Barcelona/Girona/Lleida/Tarragona), així
                    # que és un municipi més dins DT_mun/DT_mun_y (mateix patró que selected_mun).
                    # Si el municipi seleccionat ÉS la capital, no té sentit comparar-lo amb ell mateix.
                    selected_capital = selected_prov if (selected_prov and selected_prov != selected_mun) else None
                    table_cap_prod_y = table_cap_tr_y = table_cap_pr_y = table_cap_llog_y = table_cap_q = None
                    if selected_capital:
                        try:
                            table_cap_prod_y = tidy_Catalunya_anual(
                                DT_mun_y, ["Fecha"] + concatenate_lists(["iniviv_", "finviv_"], selected_capital),
                                min_year, annual_upper_bound(f"iniviv_{selected_capital}", df_annual=DT_mun_y, df_quarterly=DT_mun),
                                ["Any", "Habitatges iniciats", "Habitatges acabats"]
                            )
                            table_cap_tr_y = tidy_Catalunya_anual(
                                DT_mun_y, ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], selected_capital),
                                min_year, annual_upper_bound(f"trvivt_{selected_capital}", df_annual=DT_mun_y, df_quarterly=DT_mun),
                                ["Any", "Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"]
                            )
                            table_cap_pr_y = preus_anuals_font(DT_mun_y, DT_mun, selected_capital, table_mun_pr.columns.tolist(), min_year)
                            table_cap_llog_y = tidy_Catalunya_anual(
                                DT_mun_y, ["Fecha"] + concatenate_lists(["trvivalq_", "pmvivalq_"], selected_capital),
                                min_year, annual_upper_bound(f"trvivalq_{selected_capital}", df_annual=DT_mun_y, df_quarterly=DT_mun),
                                ["Any", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"]
                            )
                            table_cap_q = _taules_trimestrals_geo(DT_mun, selected_capital)
                        except Exception:
                            table_cap_prod_y = table_cap_tr_y = table_cap_pr_y = table_cap_llog_y = table_cap_q = None

                    # --- Comparativa amb la comarca: mateix patró que la província (línies
                    # de dalt), però a partir de la columna de comarca de DT_terr/DT_terr_y
                    # (la mateixa font que ja usa la pestanya "Comarques").
                    _comarca_sel = maestro_mun.loc[maestro_mun["Municipi"] == selected_mun, "Comarca"]
                    selected_comarca = _comarca_sel.iloc[0] if not _comarca_sel.empty and pd.notna(_comarca_sel.iloc[0]) else None
                    table_comarca_prod_y = table_comarca_tr_y = table_comarca_pr_y = table_comarca_llog_y = table_comarca_q = None
                    if selected_comarca:
                        try:
                            table_comarca_prod_y = tidy_Catalunya_anual(
                                DT_terr_y, ["Fecha"] + concatenate_lists(["iniviv_", "finviv_"], selected_comarca),
                                min_year, annual_upper_bound(f"iniviv_{selected_comarca}", df_annual=DT_terr_y, df_quarterly=DT_terr),
                                ["Any", "Habitatges iniciats", "Habitatges acabats"]
                            )
                            table_comarca_tr_y = tidy_Catalunya_anual(
                                DT_terr_y, ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], selected_comarca),
                                min_year, annual_upper_bound(f"trvivt_{selected_comarca}", df_annual=DT_terr_y, df_quarterly=DT_terr),
                                ["Any", "Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"]
                            )
                            table_comarca_pr_y = preus_anuals_font(DT_terr_y, DT_terr, selected_comarca, table_mun_pr.columns.tolist(), min_year)
                            table_comarca_llog_y = tidy_Catalunya_anual(
                                DT_terr_y, ["Fecha"] + concatenate_lists(["trvivalq_", "pmvivalq_"], selected_comarca),
                                min_year, annual_upper_bound(f"trvivalq_{selected_comarca}", df_annual=DT_terr_y, df_quarterly=DT_terr),
                                ["Any", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"]
                            )
                            table_comarca_q = _taules_trimestrals_geo(DT_terr, selected_comarca)
                        except Exception:
                            table_comarca_prod_y = table_comarca_tr_y = table_comarca_pr_y = table_comarca_llog_y = table_comarca_q = None

                    # --- Comparativa amb els 10 municipis més propers (qualsevol comarca,
                    # nomes per proximitat geogràfica real, vegeu _municipis_mes_propers).
                    def _build_yearly_tables_mun(municipi):
                        """(prod_y, tr_y, pr_y, llog_y) d'UN municipi a partir de DT_mun/DT_mun_y,
                        mateix patró que el bloc de la capital de província."""
                        try:
                            prod_y = tidy_Catalunya_anual(
                                DT_mun_y, ["Fecha"] + concatenate_lists(["iniviv_", "finviv_"], municipi),
                                min_year, annual_upper_bound(f"iniviv_{municipi}", df_annual=DT_mun_y, df_quarterly=DT_mun),
                                ["Any", "Habitatges iniciats", "Habitatges acabats"]
                            )
                            tr_y = tidy_Catalunya_anual(
                                DT_mun_y, ["Fecha"] + concatenate_lists(["trvivt_", "trvivs_", "trvivn_"], municipi),
                                min_year, annual_upper_bound(f"trvivt_{municipi}", df_annual=DT_mun_y, df_quarterly=DT_mun),
                                ["Any", "Compravendes d'habitatge total", "Compravendes d'habitatge de segona mà", "Compravendes d'habitatge nou"]
                            )
                            pr_y = preus_anuals_font(DT_mun_y, DT_mun, municipi, table_mun_pr.columns.tolist(), min_year)
                            llog_y = tidy_Catalunya_anual(
                                DT_mun_y, ["Fecha"] + concatenate_lists(["trvivalq_", "pmvivalq_"], municipi),
                                min_year, annual_upper_bound(f"trvivalq_{municipi}", df_annual=DT_mun_y, df_quarterly=DT_mun),
                                ["Any", "Nombre de contractes de lloguer", "Rendes mitjanes de lloguer"]
                            )
                            return (prod_y, tr_y, pr_y, llog_y) + _taules_trimestrals_geo(DT_mun, municipi)
                        except Exception:
                            return None

                    try:
                        # n=5 (abans 10): amb selected_mun + 10 propers, les taules amples
                        # de comparativa (_build_comp_df_wide) es sortien dels marges del PDF
                        # (pàg. 6 i 35, detectat 2026-08-14). Amb n=6 encara quedava un marge
                        # massa just (<0,5 cm; un nom de municipi llarg com "Castell d'Aro,
                        # Platja d'Aro i s'Agaró" ja el tornava a fer sortir). Amb 5 propers +
                        # selected_mun (6 columnes) el marge és còmode (~2 cm) en qualsevol cas.
                        municipis_propers = _municipis_mes_propers(selected_mun, n=5)
                    except Exception:
                        municipis_propers = [selected_mun]
                    tables_municipis_propers = {selected_mun: (table_mun_prod_y, table_mun_tr_y, table_mun_pr_y, table_mun_llog_y,
                                                               table_mun_prod, table_mun_tr, table_mun_pr, table_mun_llog)}
                    for _muni in municipis_propers:
                        if _muni == selected_mun:
                            continue
                        _tabs = _build_yearly_tables_mun(_muni)
                        if _tabs is not None:
                            tables_municipis_propers[_muni] = _tabs

                    years_mun = detect_and_coerce_years(df_mun_idescat)
                    years_pe  = detect_and_coerce_years(df_pob_ine)
                    YEARS = sorted(set(years_mun + years_pe), reverse=True)  # orden descendente global

                    df_mun_idescat = add_last_cols(df_mun_idescat, YEARS)
                    df_pob_ine  = add_last_cols(df_pob_ine, YEARS)

                    try:
                        tabla_estudi_oferta = table_mun_oferta_aux(selected_mun, [ATLAS_ANY - 1, ATLAS_ANY])
                    except:
                        tabla_estudi_oferta = None

                    # --- Comparativa de l'Estudi d'Oferta (Atlas) amb els municipis més
                    # propers (mateixa llista que la comparativa territorial): només l'edició
                    # més recent (ATLAS_ANY), les 3 tipologies (Total/Uni/Pluri).
                    try:
                        tabla_estudi_oferta_propers = [
                            _build_comp_df_oferta_propers(municipis_propers, ATLAS_ANY, tip)
                            for tip in ["TOTAL HABITATGES", "HABITATGES UNIFAMILIARS", "HABITATGES PLURIFAMILIARS"]
                        ]
                    except Exception:
                        tabla_estudi_oferta_propers = None

                    nombre_variables = NOMBRE_VARIABLES_IDESCAT
                    df_mun_idescat["variable_sin_municipi"] = df_mun_idescat["variable"].str.replace(f"_{selected_mun}$", "", regex=True)
                    df_mun_idescat["nombre_largo"] = df_mun_idescat["variable_sin_municipi"].map(nombre_variables)
                    sel = (
                        df_mun_idescat[df_mun_idescat["variable"].astype(str).str.endswith("_"+selected_mun, na=False)]
                        .sort_values("variable")
                    )


                    generar_pdf_municipi_tot(
                        selected_mun=selected_mun,
                        # Producció
                        table_mun_prod=table_mun_prod,
                        table_mun_prod_y=table_mun_prod_y,
                        table_mun_prod_pluri=table_mun_prod_pluri,
                        table_mun_prod_uni=table_mun_prod_uni,
                        selected_columns_ini=selected_columns_ini,
                        selected_columns_fin=selected_columns_fin,
                        # Compravendes
                        table_mun_tr=table_mun_tr,
                        table_mun_tr_y=table_mun_tr_y,
                        # Preus
                        table_mun_pr=table_mun_pr,
                        table_mun_pr_y=table_mun_pr_y,
                        # Superfície
                        table_mun_sup=table_mun_sup,
                        table_mun_sup_y=table_mun_sup_y,
                        # Lloguer
                        table_mun_llog=table_mun_llog,
                        table_mun_llog_y=table_mun_llog_y,
                        # Altres indicadors (ya los cargas en tu app)
                        censo_2021=censo_2021,
                        DT_mun_y=DT_mun_y,
                        idescat_muns=idescat_muns,
                        rentaneta_mun=rentaneta_mun,
                        tabla_estudi_oferta = tabla_estudi_oferta,
                        # Comparativa amb la província
                        selected_prov=selected_prov,
                        table_prov_prod_y=table_prov_prod_y,
                        table_prov_tr_y=table_prov_tr_y,
                        table_prov_pr_y=table_prov_pr_y,
                        table_prov_llog_y=table_prov_llog_y,
                        table_prov_q=table_prov_q,
                        # Comparativa amb la capital de província
                        selected_capital=selected_capital,
                        table_cap_prod_y=table_cap_prod_y,
                        table_cap_tr_y=table_cap_tr_y,
                        table_cap_pr_y=table_cap_pr_y,
                        table_cap_llog_y=table_cap_llog_y,
                        table_cap_q=table_cap_q,
                        # Comparativa amb la comarca
                        selected_comarca=selected_comarca,
                        table_comarca_prod_y=table_comarca_prod_y,
                        table_comarca_tr_y=table_comarca_tr_y,
                        table_comarca_pr_y=table_comarca_pr_y,
                        table_comarca_llog_y=table_comarca_llog_y,
                        table_comarca_q=table_comarca_q,
                        # Comparativa amb els 10 municipis més propers
                        municipis_propers=municipis_propers,
                        tables_municipis_propers=tables_municipis_propers,
                        tabla_estudi_oferta_propers=tabla_estudi_oferta_propers,
                    )
        else:
            mostra_informe_pdf_llest(selected_mun)

    st.markdown("")
    st.subheader("INFORMES DE CONJUNTURA DEL SECTOR")
    # Mateixa quadrícula de columnes que els informes sectorials, perquè les miniatures
    # quedin alineades i de la mateixa mida a les dues files.
    n_columnes = max(len(INFORMES_SECTORIALS), len(INFORMES_CONJUNTURA))
    _informe_conj = _informe_conjuntura_actual()
    for col_informe, informe in zip(st.columns(n_columnes), INFORMES_CONJUNTURA):
        with col_informe:
            url = informe.get("url")
            if informe.get("pdf_local") and _informe_conj is not None:
                url = _url_pdf_obert(_informe_conj[0], "informe_estadistic_conjuntura")
            st.markdown(_targeta_miniatura(url, informe["img"], informe["titol"], informe["titol"]), unsafe_allow_html=True)

    st.markdown("")
    st.subheader("INFORMES SECTORIALS APCE")
    cols_informes = st.columns(n_columnes)
    for col_informe, informe in zip(cols_informes, INFORMES_SECTORIALS):
        with col_informe:
            st.markdown(
                _targeta_miniatura(informe["url"], informe["img"], f'Informe Sectorial {informe["any"]}', f'Informe Sectorial {informe["any"]}'),
                unsafe_allow_html=True,
            )

if selected == "Viabilitat Financera":
    st.subheader("VIABILITAT FINANCERA")
    st.markdown(
        '<div class="viab-toc">'
        '<a href="#viab-inputs">Dades d\'entrada</a>'
        '<a href="#viab-estatic">Anàlisi estàtic</a>'
        '<a href="#viab-dinamic">Anàlisi dinàmic</a>'
        '<a href="#viab-resum">Resum de resultats</a>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div id="viab-inputs" class="viab-anchor"></div>', unsafe_allow_html=True)

    left, center, right = st.columns((1, 1, 1))
    with left:
        viab_mun = st.selectbox(
            "**Municipi del solar:**",
            maestro_mun[maestro_mun["ADD"] == "SI"]["Municipi"].unique(),
            index=maestro_mun[maestro_mun["ADD"] == "SI"]["Municipi"].tolist().index("Barcelona"),
            key="viab_mun",
        )
    with center:
        viab_superficie = _viab_number_input("**Superfície construïda (m²):**", "viab_superficie", default=3000.0, min_value=0.0, decimals=0)
    with right:
        viab_data_inici = st.date_input("**Data d'inici de l'operació:**", value=datetime.now(), key="viab_data_inici")

    # Dades de mercat ja carregades a l'app (Euríbor, BEC, preu m² per municipi):
    # s'usen com a valor per defecte, editable, en comptes que l'usuari les busqui a mà.
    _euribor_ma12 = DT_monthly[["Fecha", "Euribor_1y"]].dropna().set_index("Fecha")["Euribor_1y"].rolling(window=12).mean().dropna()
    _viab_tipo_interes_default = round(float(_euribor_ma12.iloc[-1]) + 1, 2) if not _euribor_ma12.empty else 3.0

    _bec_ma4 = DT_terr[["Fecha", "Costos_edificimitjaneres"]].dropna().set_index("Fecha")["Costos_edificimitjaneres"].rolling(window=4).mean().dropna()
    _viab_costem2_default = round(float(_bec_ma4.iloc[-1]), 1) if not _bec_ma4.empty else 1000.0

    # Preu de venda per m²: font única l'Estudi d'Oferta d'obra nova (Atlas), mateixa
    # font que la resta de l'app (veure _carrega_estudi_oferta_atlas). Es descarta el
    # valor orientatiu si l'oferta d'obra nova al municipi és massa reduïda per ser fiable.
    _viab_df_est = _carrega_estudi_oferta_atlas()
    _viab_atlas_preu, _viab_atlas_unitats, _viab_atlas_any = _viab_atlas_preu_oferta(viab_mun, _viab_df_est)
    _viab_preu_fiable = _viab_atlas_preu is not None and _viab_atlas_unitats >= VIAB_MIN_UNITATS_OFERTA
    _viab_preciom2_default = int(round(_viab_atlas_preu, 0)) if _viab_preu_fiable else None

    left, center, right = st.columns((1, 1, 1))
    with left:
        viab_tipo_interes = _viab_number_input("**Tipus d'interès (%)** — Euríbor 1 any (mitjana 12m) + 1%", "viab_tipo_interes", default=_viab_tipo_interes_default, min_value=0.0, decimals=2)
    with center:
        viab_costem2 = _viab_number_input("**Cost mitjà del m² construït (BEC)**", "viab_costem2", default=_viab_costem2_default, min_value=0.0, decimals=2)
    with right:
        viab_preciom2 = _viab_number_input(
            f"**Preu de venda per m² a {viab_mun}**", f"viab_preciom2_{viab_mun}", default=_viab_preciom2_default,
            min_value=0.0, decimals=0, placeholder=None if _viab_preu_fiable else "Introdueix el preu manualment",
        )
        if _viab_preu_fiable:
            st.caption(f"{_viab_atlas_unitats} habitatges nous en oferta (font: Estudi d'Oferta d'obra nova APCE, informe 1S{_viab_atlas_any}).")
        else:
            st.caption(f"Avís: només {_viab_atlas_unitats} habitatges nous en oferta al municipi (mínim {VIAB_MIN_UNITATS_OFERTA} per a un preu orientatiu fiable). Introdueix el preu manualment.")

    viab_metode = st.radio("**Mètode de càlcul del sòl:**", ("Fixar rendibilitat abans d'impostos i interessos", "Fixar preu del sòl"), horizontal=True, key="viab_metode")
    if viab_metode == "Fixar rendibilitat abans d'impostos i interessos":
        viab_preu_solar_manual = None
        with st.columns(3)[0]:
            viab_rendibilitat = st.slider("**Rendibilitat objectiu (%)**", 0, 50, value=10, key="viab_rendibilitat")
    else:
        viab_rendibilitat = None
        with st.columns(3)[0]:
            viab_preu_solar_manual = _viab_number_input(
                "**Cost del sòl (€)**", f"viab_preu_solar_manual_{viab_mun}", default=None,
                min_value=0.0, decimals=0, placeholder="Introdueix el preu del sòl",
            )
    _viab_solar_missing = viab_metode == "Fixar preu del sòl" and not viab_preu_solar_manual
    if _viab_solar_missing:
        st.warning("Introdueix el cost del sòl (€) per calcular l'anàlisi de viabilitat.")

    quarters = [_viab_add_quarters(viab_data_inici, i) for i in range(VIAB_MAX_TRIM)]
    st.markdown(f'<div class="any-linia">Trimestre d\'inici: {quarters[0]}</div>', unsafe_allow_html=True)

    with st.expander("Corbes d'evolució trimestral (% per trimestre, editable)"):
        st.caption("Cada fila reparteix el 100% d'un concepte (construcció, vendes, sòl...) entre els trimestres de la promoció. Els percentatges de cada fila haurien de sumar 100; si no hi sumen, es reescalen automàticament de manera proporcional.")
        _viab_curves_pct = (_viab_default_curves(quarters) * 100).round(1)
        _viab_curves_edited = st.data_editor(_viab_curves_pct, key="viab_curves_editor")
        curves = _viab_curves_edited / 100
        row_sums = curves.sum(axis=1).replace(0, 1)
        curves = curves.div(row_sums, axis=0)  # normalitza per si l'usuari desquadra una fila

    with st.expander("Hipòtesis i percentatges (editable)"):
        h1, h2, h3 = st.columns(3)
        with h1:
            viab_recursos_propis_pct = _viab_number_input(
                "**Recursos propis (%)**", "viab_recursos_propis_pct", default=VIAB_RECURSOS_PROPIS_PCT * 100,
                min_value=0.0, decimals=1, help="Sobre els ingressos per vendes. La resta (100% − aquest valor) es finança amb crèdit.",
            )
            viab_honoraris_pct = _viab_number_input("**Honoraris tècnics (%)**", "viab_honoraris_pct", default=VIAB_HONORARIS_PCT * 100, min_value=0.0, decimals=1, help="Sobre el cost d'edificació (BEC).")
            viab_admin_promocio_pct = _viab_number_input("**Administració de la promoció (%)**", "viab_admin_promocio_pct", default=VIAB_ADMIN_PROMOCIO_PCT * 100, min_value=0.0, decimals=1, help="Sobre el cost d'edificació (BEC).")
            viab_iva_solar_pct = _viab_number_input("**IVA solar (%)**", "viab_iva_solar_pct", default=VIAB_IVA_SOLAR_PCT * 100, min_value=0.0, decimals=1, help="Sobre el preu del sòl.")
        with h2:
            viab_otros_solar_pct = _viab_number_input("**Altres costos del sòl (%)**", "viab_otros_solar_pct", default=VIAB_OTROS_SOLAR_PCT * 100, min_value=0.0, decimals=1, help="Sobre el preu del sòl. Notaria, registre, impostos de la transmissió...")
            viab_llicencies_pct = _viab_number_input("**Llicències (%)**", "viab_llicencies_pct", default=VIAB_LLICENCIES_PCT * 100, min_value=0.0, decimals=1, help="Sobre el cost d'edificació (BEC).")
            viab_comercialitzacio_pct = _viab_number_input("**Comercialització (%)**", "viab_comercialitzacio_pct", default=VIAB_COMERCIALITZACIO_PCT * 100, min_value=0.0, decimals=1, help="Sobre els ingressos per vendes.")
            viab_iva_edificacio_pct = _viab_number_input("**IVA edificació (%)**", "viab_iva_edificacio_pct", default=VIAB_IVA_EDIFICACIO_PCT * 100, min_value=0.0, decimals=1, help="Sobre el cost d'edificació (BEC).")
        with h3:
            viab_gastos_legals_pct = _viab_number_input("**Despeses legals (%)**", "viab_gastos_legals_pct", default=VIAB_GASTOS_LEGALS_PCT * 100, min_value=0.0, decimals=1, help="Sobre el cost d'edificació (BEC).")
            viab_altres_edif_pct = _viab_number_input("**Altres costos edificació (%)**", "viab_altres_edif_pct", default=VIAB_ALTRES_EDIF_PCT * 100, min_value=0.0, decimals=1, help="Sobre el cost d'edificació (BEC).")
            viab_gastos_constitucio_pct = _viab_number_input("**Despeses de constitució del crèdit (%)**", "viab_gastos_constitucio_pct", default=VIAB_GASTOS_CONSTITUCIO_PCT * 100, min_value=0.0, decimals=1, help="Sobre l'import del crèdit concedit.")
        viab_credit_pct = 100.0 - viab_recursos_propis_pct
        st.caption(f"Crèdit: {viab_credit_pct:.1f}% (derivat de 100% − recursos propis).")

    if not _viab_solar_missing:
        _viab_mode = "rentabilitat" if viab_metode == "Fixar rendibilitat abans d'impostos i interessos" else "preu_solar"
        _viab_pct_kwargs = dict(
            recursos_propis_pct=viab_recursos_propis_pct / 100, credit_pct=viab_credit_pct / 100,
            otros_solar_pct=viab_otros_solar_pct / 100, honoraris_pct=viab_honoraris_pct / 100,
            llicencies_pct=viab_llicencies_pct / 100, gastos_legals_pct=viab_gastos_legals_pct / 100,
            altres_edif_pct=viab_altres_edif_pct / 100, admin_promocio_pct=viab_admin_promocio_pct / 100,
            comercialitzacio_pct=viab_comercialitzacio_pct / 100, gastos_constitucio_pct=viab_gastos_constitucio_pct / 100,
        )
        estatic_pre = _viab_calcul_estatic(
            _viab_mode, viab_superficie, viab_preciom2, viab_costem2, viab_tipo_interes,
            rentabilidad_pct=viab_rendibilitat, preu_solar_manual=viab_preu_solar_manual, intereses_hipoteca=0.0,
            **_viab_pct_kwargs,
        )
        dinamic_df, total_intereses = _viab_calcul_dinamic(
            estatic_pre, curves, quarters, viab_tipo_interes,
            iva_solar_pct=viab_iva_solar_pct / 100, iva_edificacio_pct=viab_iva_edificacio_pct / 100,
            credit_pct=viab_credit_pct / 100,
        )
        estatic = _viab_calcul_estatic(
            _viab_mode, viab_superficie, viab_preciom2, viab_costem2, viab_tipo_interes,
            rentabilidad_pct=viab_rendibilitat, preu_solar_manual=viab_preu_solar_manual, intereses_hipoteca=total_intereses,
            **_viab_pct_kwargs,
        )

        if estatic["solar1"] < 0:
            st.error("El cost del sòl surt negatiu amb la rendibilitat objectiu triada. Redueix el percentatge de rendibilitat.")

        st.markdown("")
        st.markdown('<div id="viab-estatic" class="viab-anchor"></div>', unsafe_allow_html=True)
        st.subheader("ANÀLISI ESTÀTIC — COMPTE DE RESULTATS")
        left, right = st.columns((1, 1))
        with left:
            st.markdown("**DESPESES**")
            st_metric(label="Sòl (+ altres costos del sòl)", value=f"{estatic['total_solar']:,.0f} €")
            st_metric(label="Edificació (+ honoraris, llicències, despeses legals, altres)", value=f"{estatic['total_edificacion']:,.0f} €")
            st_metric(label="Administració de la promoció", value=f"{estatic['admin1']:,.0f} €")
            st_metric(label="Comercialització", value=f"{estatic['admin2']:,.0f} €")
            st_metric(label="**TOTAL DESPESES**", value=f"{estatic['total_gastos']:,.0f} €")
        with right:
            st.markdown("**INGRESSOS I RESULTAT**")
            st_metric(label="Ingressos per vendes", value=f"{estatic['ingresos']:,.0f} €")
            st_metric(label="**BAII** (abans d'impostos i interessos)", value=f"{estatic['baii']:,.0f} €")
            st_metric(label="Interessos hipoteca", value=f"{total_intereses:,.0f} €")
            st_metric(label="Despeses de constitució", value=f"{estatic['gastos_constitucio']:,.0f} €")
            st_metric(label="**BAI** (abans d'impostos)", value=f"{estatic['bai']:,.0f} €")

        st.markdown("")
        st.markdown('<div id="viab-dinamic" class="viab-anchor"></div>', unsafe_allow_html=True)
        st.subheader("ANÀLISI DINÀMIC — CASH FLOWS TRIMESTRALS")
        dinamic_display = dinamic_df.copy()
        dinamic_display["TOTAL"] = dinamic_display.sum(axis=1)
        st.markdown(taula_html_es(dinamic_display.round(0), precision=0), unsafe_allow_html=True)
        st.markdown(filedownload(dinamic_display, "Viabilitat_cashflows.xlsx"), unsafe_allow_html=True)

        left, right = st.columns((1, 1))
        with left:
            _viab_fig1 = go.Figure()
            _viab_fig1.add_trace(go.Bar(x=quarters, y=dinamic_df.loc["CASH FLOW ABANS DE FINANÇAMENT", quarters], name="Abans de finançament", marker=dict(color=PLOTLY_PALETTE[0])))
            _viab_fig1.add_trace(go.Scatter(x=quarters, y=dinamic_df.loc["CASH FLOW ABANS DE FINANÇAMENT ACUM", quarters], name="Acumulat", mode="lines+markers", line=dict(color=PLOTLY_PALETTE[1])))
            _viab_fig1.update_layout(_plotly_layout("Cash flow abans de finançament", "€", title_x="Trimestre"))
            st_plotly_chart(_viab_fig1, use_container_width=True, responsive=True)
        with right:
            _viab_fig2 = go.Figure()
            _viab_fig2.add_trace(go.Bar(x=quarters, y=dinamic_df.loc["CASH FLOW DESPRÉS DE FINANÇAMENT", quarters], name="Després de finançament", marker=dict(color=PLOTLY_PALETTE[0])))
            _viab_fig2.add_trace(go.Scatter(x=quarters, y=dinamic_df.loc["CASH FLOW DESPRÉS DE FINANÇAMENT ACUM", quarters], name="Acumulat", mode="lines+markers", line=dict(color=PLOTLY_PALETTE[1])))
            _viab_fig2.update_layout(_plotly_layout("Cash flow després de finançament", "€", title_x="Trimestre"))
            st_plotly_chart(_viab_fig2, use_container_width=True, responsive=True)

        st.markdown("")
        st.markdown('<div id="viab-resum" class="viab-anchor"></div>', unsafe_allow_html=True)
        st.subheader("RESUM DE RESULTATS")
        _viab_cf_despues = dinamic_df.loc["CASH FLOW DESPRÉS DE FINANÇAMENT", quarters]
        _viab_cf_despues_acum = dinamic_df.loc["CASH FLOW DESPRÉS DE FINANÇAMENT ACUM", quarters]
        _viab_tir = _viab_calcula_tir(_viab_cf_despues.values)
        _viab_payback = _viab_calcula_payback(_viab_cf_despues_acum)
        _viab_roe = (estatic["bai"] / estatic["recursos_propis"]) * 100 if estatic["recursos_propis"] else np.nan
        _viab_roi = (estatic["baii"] / estatic["total_gastos"]) * 100 if estatic["total_gastos"] else np.nan

        left, center, right = st.columns((1, 1, 1))
        with left:
            st_metric(label="**BAI**", value=f"{estatic['bai']:,.0f} €")
            st_metric(label="**ROE** (retorn recursos propis)", value=f"{_viab_roe:.1f}%" if pd.notna(_viab_roe) else "No disponible")
        with center:
            st_metric(label="**ROI** (retorn de la inversió)", value=f"{_viab_roi:.1f}%" if pd.notna(_viab_roi) else "No disponible")
            st_metric(label="**TIR** anualitzada", value=f"{_viab_tir:.1f}%" if pd.notna(_viab_tir) else "No disponible")
        with right:
            st_metric(label="**Payback**", value=str(_viab_payback) if _viab_payback else "No s'assoleix en el període")

        _viab_inputs_df = pd.DataFrame({
            "Camp": [
                "Municipi del solar", "Superfície construïda (m²)", "Data d'inici de l'operació",
                "Tipus d'interès (%)", "Cost mitjà del m² construït - BEC (€)", f"Preu de venda per m² ({viab_mun}) (€)",
                "Mètode de càlcul del sòl", "Rendibilitat objectiu (%)", "Cost del sòl fixat manualment (€)",
            ],
            "Valor": [
                viab_mun, viab_superficie, str(viab_data_inici),
                viab_tipo_interes, viab_costem2, viab_preciom2,
                viab_metode, viab_rendibilitat, viab_preu_solar_manual,
            ],
        })
        _viab_hipotesis_df = pd.DataFrame({
            "Hipòtesi": [
                "Recursos propis (%)", "Crèdit (%)", "Honoraris tècnics (%)", "Administració de la promoció (%)",
                "IVA solar (%)", "Altres costos del sòl (%)", "Llicències (%)", "Comercialització (%)",
                "IVA edificació (%)", "Despeses legals (%)", "Altres costos edificació (%)",
                "Despeses de constitució del crèdit (%)",
            ],
            "Valor (%)": [
                viab_recursos_propis_pct, viab_credit_pct, viab_honoraris_pct, viab_admin_promocio_pct,
                viab_iva_solar_pct, viab_otros_solar_pct, viab_llicencies_pct, viab_comercialitzacio_pct,
                viab_iva_edificacio_pct, viab_gastos_legals_pct, viab_altres_edif_pct, viab_gastos_constitucio_pct,
            ],
        })
        _viab_estatic_df = pd.DataFrame({
            "Concepte": [
                "Sòl (+ altres costos del sòl)", "Edificació (+ honoraris, llicències, despeses legals, altres)",
                "Administració de la promoció", "Comercialització", "TOTAL DESPESES",
                "Ingressos per vendes", "BAII (abans d'impostos i interessos)", "Interessos hipoteca",
                "Despeses de constitució", "BAI (abans d'impostos)",
            ],
            "Import (€)": [
                estatic["total_solar"], estatic["total_edificacion"], estatic["admin1"], estatic["admin2"], estatic["total_gastos"],
                estatic["ingresos"], estatic["baii"], total_intereses, estatic["gastos_constitucio"], estatic["bai"],
            ],
        })
        _viab_resum_df = pd.DataFrame({
            "Indicador": ["BAI (€)", "ROE - retorn recursos propis (%)", "ROI - retorn de la inversió (%)", "TIR anualitzada (%)", "Payback"],
            "Valor": [estatic["bai"], _viab_roe, _viab_roi, _viab_tir, str(_viab_payback) if _viab_payback else "No s'assoleix en el període"],
        })

        def _viab_build_resum_excel():
            from openpyxl.styles import Font, PatternFill, Alignment
            from openpyxl.utils import get_column_letter

            BRAND_FILL = PatternFill(start_color="C1571E", end_color="C1571E", fill_type="solid")
            BRAND_FONT = Font(color="FFFFFF", bold=True)
            TOTAL_FILL = PatternFill(start_color="E3A94C", end_color="E3A94C", fill_type="solid")

            def _style_header(ws):
                for cell in ws[1]:
                    cell.fill = BRAND_FILL
                    cell.font = BRAND_FONT
                    cell.alignment = Alignment(horizontal="center", vertical="center")

            def _autofit(ws):
                for col_idx in range(1, ws.max_column + 1):
                    letter = get_column_letter(col_idx)
                    max_len = max((len(str(ws.cell(r, col_idx).value)) for r in range(1, ws.max_row + 1) if ws.cell(r, col_idx).value is not None), default=8)
                    ws.column_dimensions[letter].width = min(max(max_len + 2, 10), 40)

            def _format_label_value(ws):
                # Els valors barregen text, €, % i m² dins la mateixa columna "Valor": el format
                # es decideix mirant la unitat entre parèntesis de l'etiqueta de cada fila.
                for label_cell, value_cell in ws.iter_rows(min_row=2, min_col=1, max_col=2):
                    if not isinstance(value_cell.value, (int, float)):
                        continue
                    label = str(label_cell.value or "")
                    if "(%)" in label:
                        value_cell.number_format = '0.0"%"'
                    elif "(€)" in label:
                        value_cell.number_format = '#,##0 €'
                    elif "(m²)" in label:
                        value_cell.number_format = '#,##0" m²"'

            def _format_block(ws, fmt, min_row=2, min_col=1):
                for row in ws.iter_rows(min_row=min_row, min_col=min_col):
                    for cell in row:
                        if isinstance(cell.value, (int, float)):
                            cell.number_format = fmt

            def _highlight_total_column(ws):
                total_col = next((c.column for c in ws[1] if c.value == "TOTAL"), None)
                if total_col is None:
                    return
                for row in ws.iter_rows(min_row=2, min_col=total_col, max_col=total_col):
                    for cell in row:
                        cell.font = Font(bold=True)
                        cell.fill = TOTAL_FILL

            towrite = io.BytesIO()
            with pd.ExcelWriter(towrite, engine="openpyxl") as writer:
                _viab_resum_df.to_excel(writer, sheet_name="Resum de resultats", index=False, header=True)
                _viab_inputs_df.to_excel(writer, sheet_name="Dades d'entrada", index=False, header=True)
                _viab_hipotesis_df.to_excel(writer, sheet_name="Hipòtesis (%)", index=False, header=True)
                _viab_curves_edited.to_excel(writer, sheet_name="Corbes trimestrals (%)", index=True, header=True)
                _viab_estatic_df.to_excel(writer, sheet_name="Anàlisi estàtic", index=False, header=True)
                dinamic_display.to_excel(writer, sheet_name="Anàlisi dinàmic", index=True, header=True)

                ws_resum = writer.sheets["Resum de resultats"]
                _style_header(ws_resum)
                _format_label_value(ws_resum)
                ws_resum.freeze_panes = "A2"

                ws_inputs = writer.sheets["Dades d'entrada"]
                _style_header(ws_inputs)
                _format_label_value(ws_inputs)
                ws_inputs.freeze_panes = "A2"

                ws_hip = writer.sheets["Hipòtesis (%)"]
                _style_header(ws_hip)
                _format_block(ws_hip, '0.0"%"', min_col=2)
                ws_hip.freeze_panes = "A2"

                ws_curves = writer.sheets["Corbes trimestrals (%)"]
                _style_header(ws_curves)
                _format_block(ws_curves, '0.0"%"', min_col=2)
                ws_curves.freeze_panes = "B2"

                ws_estatic = writer.sheets["Anàlisi estàtic"]
                _style_header(ws_estatic)
                _format_block(ws_estatic, '#,##0 €', min_col=2)
                ws_estatic.freeze_panes = "A2"

                ws_dinamic = writer.sheets["Anàlisi dinàmic"]
                _style_header(ws_dinamic)
                _format_block(ws_dinamic, '#,##0 €', min_col=2)
                _highlight_total_column(ws_dinamic)
                ws_dinamic.freeze_panes = "B2"

                for ws in (ws_resum, ws_inputs, ws_hip, ws_curves, ws_estatic, ws_dinamic):
                    _autofit(ws)

            towrite.seek(0)
            b64 = base64.b64encode(towrite.read()).decode("latin-1")
            return f'''<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="Viabilitat_resum_complet.xlsx">
            <button class="download-button">Descarregar Resultats</button></a>'''

        st.markdown("")
        st.markdown(_viab_build_resum_excel(), unsafe_allow_html=True)

############################################################ ESTUDI D'OFERTA D'OBRA NOVA APCE (afegit) ############################################################
# Integració autocontinguda de Z:\ESTUDIS\APP\Estudi-oferta\Estudi_oferta_atlas.py com a nova
# pestanya. Tot aquest bloc porta el prefix "oferta_" per blindar-lo de qualsevol col·lisió de
# nom amb la resta del fitxer -- en especial filedownload, load_css_file i load_shp, que
# existeixen A L'ALTRE fitxer amb una implementació diferent i que NO es reutilitzen ni se
# sobreescriuen aquí (es creen versions pròpies, independents, amb la lògica de l'app de
# referència). No es toca ni es modifica res del que ja existia abans d'aquest bloc: només
# s'hi afegeix codi nou.
# Es reutilitzen expressament (no hi ha col·lisió i mantenen una única font de veritat):
# SHAPEFILE_MUN, PLOTLY_PALETTE, CSS_COLORS,
# taula_html_es, _es_num_str, st_plotly_chart, i el switch de tema clar/fosc ja existent
# (st.session_state["theme"]) -- NO s'afegeix un segon selector de tema.

# Edicions de la web: surten d'OFERTA_PUBLICADA (a dalt de tot). A la plantilla dels primers semestres es diuen per l'any.
OFERTA_HABITATGES = Path(DATA_FILE_ATLAS_OFERTA)
OFERTA_PERIODES = {p: p[:4] if OFERTA_ES_1S else f"2S{p[:4]}" for p in ATLAS_PERIODES}
OFERTA_EDICIONS = list(OFERTA_PERIODES.values())


def oferta_comparables(edicio):
    """El mateix semestre fins a l'edició triada, en ordre cronològic."""
    return [e for e in OFERTA_EDICIONS if e[:2] == edicio[:2] and e <= edicio]

# Colors: els dels gràfics surten de la paleta única de l'app (a dalt de tot, «Colors dels
# gràfics»); els degradats dels mapes, de CSS_COLORS.
OFERTA_COLOR_BARRES = COLOR_TERRACOTA      # color principal de barres (mateix criteri que bar_plotly/line_plotly)
OFERTA_COLOR_ACCENT = COLOR_BLAU           # segona sèrie
OFERTA_COLOR_CLAR = CSS_COLORS["accent"]   # taronja clar: extrem "baix" dels degradats dels mapes
OFERTA_COLOR_FOSC = CSS_COLORS["primary"]  # taronja fosc: extrem "alt" dels degradats dels mapes
OFERTA_COLOR_MUTED = "#6B6B6B"             # gris: contorns/textos secundaris
OFERTA_COLOR_SURFACE = "#fff7ed"           # superfície clara (LIGHT_THEME["surface-solid"])
OFERTA_COLOR_FONS_GRAFIC = "rgba(0, 0, 0, 0)"  # fons transparent, mateix criteri que _plotly_layout

OFERTA_TITOL_AMBIT = {
    "Metropolità": "Àmbit metropolità",
    "Comarques Gironines": "Àmbit de les Comarques Gironines",
    "Penedès": "Àmbit del Penedès",
    "Camp de Tarragona": "Àmbit del Camp de Tarragona",
    "Alt Pirineu i Aran": "Àmbit de l'Alt Pirineu i Aran",
    "Ponent": "Àmbit de Ponent",
    "Comarques Centrals": "Àmbit de les Comarques Centrals",
    "Terres de l'Ebre": "Àmbit de les Terres de l'Ebre",
}

OFERTA_COM_ES = "Perfil de l'habitatge"
OFERTA_QUE_INCLOU = "Equipaments i prestacions"
OFERTA_BLOCS = {
    OFERTA_COM_ES: ["Tipologia", "Espais exteriors", "Dormitoris", "Banys i lavabos",
                    "Distribució de la cuina", "Placa de cocció", "Tipus d'edifici", "Estat de l'obra",
                    "Obra nova o rehabilitació", "Qui anuncia l'habitatge"],
    OFERTA_QUE_INCLOU: ["Aparcament", "Equipaments", "Tipus de calefacció",
                        "Climatització i energia", "Qualificació energètica", "Interior i acabats"],
}

# Una sola categoria per habitatge. Les dades desconegudes formen part de la base.
OFERTA_CATEGORIES = {
    "Tipologia": ("tipologia_detalle", {
        "Plurifamiliar": "Plurifamiliar",
        "Unifamiliar adosada o pareada": "Unifamiliar adossat o aparellat",
        "Unifamiliar aislada": "Unifamiliar aïllat",
        "Unifamiliar sin especificar": "Unifamiliar sense especificar",
    }),
    "Espais exteriors": ("exteriors", {
        2: "Només terrassa", 1: "Només balcó", 3: "Terrassa i balcó", 0: "No consta",
    }),
    "Dormitoris": ("Total dormitoris_cat", {
        "0D": "Sense dormitoris", "1D": "1 dormitori", "2D": "2 dormitoris",
        "3D": "3 dormitoris", "4+D": "4 o més dormitoris",
    }),
    "Banys i lavabos": ("banys_grup", {
        0: "Sense banys", 1: "1 bany", 2: "2 banys", 3: "3 banys", 4: "4 o més banys",
    }),
    "Distribució de la cuina": ("cocina_distribucion", {
        "americana": "Oberta o americana", "estandar": "Estàndard", "not_stated": "No consta",
    }),
    "Placa de cocció": ("cocina_placa", {
        "induccion": "Inducció", "vitroceramica": "Vitroceràmica", "gas": "Gas", "other": "Altres", "not_stated": "No consta",
    }),
    "Tipus d'edifici": ("tipo_edificio", {
        "bloque_abierto": "Bloc obert", "bloque_cerrado": "Bloc tancat",
        "unifamiliar_adosado": "Unifamiliar adossat", "unifamiliar_aislado": "Unifamiliar aïllat",
    }),
    "Estat de l'obra": ("estado_construccion", {
        "en_construccion": "En construcció", "llave_en_mano": "Claus en mà",
    }),
    "Obra nova o rehabilitació": ("development_type", {
        "greenfield": "Nova construcció", "refurbishment": "Rehabilitació",
    }),
    "Qui anuncia l'habitatge": ("advertiser_type", {
        "broker": "Intermediari", "developer": "Promotor",
    }),
    "Aparcament": ("aparcamiento", {
        "Incluida en el precio": "Plaça inclosa en el preu",
        "Aparte, con precio": "Plaça amb preu a part",
        "Con plaza, sin detalle": "Plaça sense més detall",
        "Sin plaza indicada": "No consta",
    }),
    "Tipus de calefacció": ("calefaccion", {
        "Bomba de frío/calor": "Bomba de fred i calor", "Eléctrica": "Elèctrica", "Gas": "Gas",
        "Otro o sin especificar": "Altres o sense especificar", "No dispone": "Sense calefacció",
        "No consta": "No consta",
    }),
    "Qualificació energètica": ("QENERGC", {
        **{lletra: lletra for lletra in "ABCDEFG"}, "En tràmit": "En tràmit", "No consta": "No consta",
    }),
}

# Cada anunci pot esmentar més d'una característica.
OFERTA_MENCIONS = {
    "Interior i acabats": {
        "fitted_wardrobes": "Armaris encastats", "parquet": "Parquet",
        "duplex": "Dúplex", "attic": "Àtic", "buhardilla": "Golfes", "lavadero": "Safareig",
    },
    "Climatització i energia": {
        "air_conditioning": "Aire condicionat", "bomba_calor": "Bomba de calor",
        "heating_individual": "Calefacció individual", "heating_central": "Calefacció central",
        "placas_solares": "Plaques solars",
    },
    "Equipaments": {
        "lift": "Ascensor", "storage": "Traster", "swimming_pool": "Piscina", "garden": "Jardí",
        "sports": "Zona esportiva", "parque_infantil": "Parc infantil", "sala_juegos": "Sala de jocs",
        "sauna": "Sauna", "doorman": "Consergeria", "reduced_mobility_access": "Accés adaptat",
    },
}

OFERTA_COLUMNES_NECESSARIES = [
    "period_id", "ID", "municipality", "province", "municipality_id", "nom_amb", "corona",
    "bcn_district", "price", "price_m2_util", "useful_size", "bedrooms", "bathrooms",
    "clase_vivienda", "energy_certification_type", "latitude", "longitude", "terrace",
]
# No són a totes les bases. Els gràfics d'un semestre que no les té no surten (vegeu oferta_bloc_informat).
OFERTA_COLUMNES_OPCIONALS = [
    "balcon", "tipologia_detalle", "cocina_distribucion", "cocina_placa", "calefaccion", "heating_type",
    "aparcamiento", "precio_plaza_aparte", "characteristics",
    "tipo_edificio", "estado_construccion", "development_type", "advertiser_type",
    *[camp for grup in OFERTA_MENCIONS.values() for camp in grup],
]

def oferta_netejar_text(serie):
    return serie.astype("string").str.strip().replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})


def oferta_categoritzar_dormitoris(valor):
    if pd.isna(valor):
        return pd.NA
    valor = int(valor)
    return "4+D" if valor >= 4 else f"{valor}D"


def oferta_normalitzar_certificat_energetic(valor):
    if pd.isna(valor):
        return "No consta"
    valor = str(valor).strip().upper()
    if valor in ["A", "B", "C", "D", "E", "F", "G"]:
        return valor
    if "TRAM" in valor or "TRÁM" in valor or "TRÀM" in valor or "PROCESS" in valor:
        return "En tràmit"
    return "No consta"


def oferta_validar_columnes(df):
    faltants = [col for col in OFERTA_COLUMNES_NECESSARIES if col not in df.columns]
    if faltants:
        raise ValueError("Falten columnes necessàries a la base de dades: " + ", ".join(faltants))


def oferta_normalitzar_dades(df):
    oferta_validar_columnes(df)
    df = df.loc[df["period_id"].isin(OFERTA_PERIODES)].reindex(columns=OFERTA_COLUMNES_NECESSARIES + OFERTA_COLUMNES_OPCIONALS)
    for col in ["period_id", "municipality", "province", "nom_amb", "corona", "bcn_district",
                "tipologia_detalle", "aparcamiento", "calefaccion", "heating_type", "cocina_distribucion", "cocina_placa",
                "tipo_edificio", "estado_construccion", "development_type", "advertiser_type"]:
        df[col] = oferta_netejar_text(df[col])
    for col in ["ID", "municipality_id", "price", "price_m2_util", "useful_size", "bedrooms",
                "bathrooms", "latitude", "longitude", "terrace", "balcon", "precio_plaza_aparte",
                *[camp for grup in OFERTA_MENCIONS.values() for camp in grup]]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Una característica sense cap habitatge en tot un semestre és una dada que l'Atlas no va informar (àtic i dúplex, 1S2025),
    # no un zero: queda buida i així no dona cap variació falsa.
    for camp in [camp for grup in OFERTA_MENCIONS.values() for camp in grup]:
        df[camp] = df[camp].where(df.groupby("period_id")[camp].transform("sum") > 0)
    return df


def oferta_adaptar_dades(df):
    df = oferta_normalitzar_dades(df)

    df["Període"] = df["period_id"].map(OFERTA_PERIODES)
    df["Municipi"] = df["municipality"]
    df["PROVINCIA"] = df["province"]
    df["TERRITORI"] = df["nom_amb"]
    df["Corona"] = df["corona"].str.replace(r"^\d+ ", "", regex=True).str.replace(" Corona", " corona", regex=False)
    df["Nom DIST"] = df["bcn_district"]
    df["CODIMUN"] = df["municipality_id"]

    df["Preu mitjà"] = df["price"]
    df["Preu m2 útil"] = df["price_m2_util"]
    df["Superfície útil"] = df["useful_size"]
    df["Total dormitoris"] = df["bedrooms"]
    df["Banys i lavabos"] = df["bathrooms"]
    df["Total dormitoris_cat"] = df["bedrooms"].apply(oferta_categoritzar_dormitoris)
    df["banys_grup"] = df["bathrooms"].clip(upper=4)
    df["exteriors"] = 2 * df["terrace"].eq(1).astype(int) + df["balcon"].eq(1).astype(int)

    df["TIPOG"] = np.where(
        df["clase_vivienda"].astype("string").str.lower().eq("unifamiliar"),
        "Habitatges unifamiliars", "Habitatges plurifamiliars",
    )
    df["QENERGC"] = df["energy_certification_type"].apply(oferta_normalitzar_certificat_energetic)
    return df


def oferta_afegir_comarques(df, mestre):
    """Correspondència pel codi INE. El mapa de codis no pot multiplicar habitatges."""
    assignacio = mestre[["Codi", "Comarca"]].copy()
    assignacio["Codi"] = pd.to_numeric(assignacio["Codi"], errors="coerce")
    assignacio = assignacio[assignacio["Codi"].isin(df["CODIMUN"])].drop_duplicates()
    df["Comarca"] = df["CODIMUN"].map(assignacio.set_index("Codi")["Comarca"])
    return df


@st.cache_data(show_spinner="Carregant les dades de l'Estudi d'oferta...")
def oferta_carregant_dades(ruta, mtime_ns, mida):
    """La signatura del JSON invalida la memòria cau quan canvia el lliurament."""
    df = pd.read_json(ruta, orient="records")  # Fitxes semestrals amb característiques
    df = oferta_adaptar_dades(df)
    return oferta1s_adaptar_dades(df) if OFERTA_ES_1S else df


def oferta_dades_edicio(df, edicio):
    return df.loc[df["Període"] == edicio].copy()


def oferta_preparar_fig(fig):
    fig.update_layout(
        paper_bgcolor=OFERTA_COLOR_FONS_GRAFIC,
        plot_bgcolor=OFERTA_COLOR_FONS_GRAFIC,
        margin=dict(l=20, r=20, t=50, b=30),
    )
    # st_plotly_chart (reutilitzat per pintar aquests gràfics) fixa title.font sense
    # title.text; si la figura no té cap títol propi, Plotly mostra literalment
    # "undefined". La majoria d'aquests gràfics no en porten (el títol el posa el
    # markdown de sobre, via oferta_mostra), així que aquí es garanteix un text buit.
    if fig.layout.title is None or fig.layout.title.text is None:
        fig.update_layout(title=dict(text=""))
    return fig


def oferta_mostra(titol, figura):
    st.markdown(f"**{titol}**")
    st_plotly_chart(figura, use_container_width=True, responsive=True)


def oferta_titol_seccio(text):
    st.subheader(text)


def oferta_fig_no_disponible(titulo, motivo):
    fig = go.Figure()
    fig.add_annotation(
        text=f"<b>{titulo}</b><br>{motivo}",
        x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
        font=dict(size=14), align="center",
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=350)
    return oferta_preparar_fig(fig)


def oferta_mitjana(s):
    return pd.to_numeric(s, errors="coerce").mean()


def oferta_pct(value, total):
    if total in [0, None] or pd.isna(total):
        return pd.NA
    return value * 100 / total


def oferta_format_num(x, decimals=1):
    if pd.isna(x):
        return "n.d."
    return _es_num_str(f"{x:,.{decimals}f}")


def oferta_format_catala(x):
    if pd.isna(x):
        return "n.d."
    return _es_num_str(f"{x:,.0f}")


def oferta_resum_basic(df_hab):
    if df_hab.empty:
        return {"unitats": 0, "preu": pd.NA, "preum2": pd.NA, "superficie": pd.NA}
    return {
        "unitats": len(df_hab),
        "preu": oferta_mitjana(df_hab["Preu mitjà"]),
        "preum2": oferta_mitjana(df_hab["Preu m2 útil"]),
        "superficie": oferta_mitjana(df_hab["Superfície útil"]),
    }


def oferta_text_resum_cat(df_hab, edicio):
    r = oferta_resum_basic(df_hab)
    municipis = df_hab["Municipi"].nunique()
    top_mun = df_hab["Municipi"].value_counts().head(5).index.tolist()
    top_mun_txt = ", ".join(top_mun) if top_mun else "n.d."
    return f"""
    <p style="margin-top: 10px">
    L'Estudi d'Oferta de Nova Construcció per a {edicio} inclou {oferta_format_num(r['unitats'],0)} habitatges únics en oferta, distribuïts en {oferta_format_num(municipis,0)} municipis de Catalunya.
    El preu mitjà dels habitatges és de {oferta_format_num(r['preu'],0)} €, el preu mitjà per m² útil és de {oferta_format_num(r['preum2'],0)} €/m² i la superfície útil mitjana se situa en {oferta_format_num(r['superficie'],1)} m².
    Els municipis amb més habitatges detectats en la mostra són: {top_mun_txt}.
    </p>
    """


def oferta_text_resum_geo(df_hab, geo, columna_geo, edicio):
    df = df_hab[df_hab[columna_geo] == geo].copy()
    r = oferta_resum_basic(df)
    total = len(df_hab)
    pes = oferta_pct(len(df), total)
    return f"""
    Els resultats de l'Estudi d'Oferta de nova construcció de {edicio} per a {geo} mostren {oferta_format_num(r['unitats'],0)} habitatges en oferta, que representen el {oferta_format_num(pes,1)}% de la mostra filtrada.
    El preu mitjà dels habitatges en venda és de {oferta_format_num(r['preu'],0)} €, amb una superfície útil mitjana de {oferta_format_num(r['superficie'],1)} m².
    Per tant, el preu per m² útil se situa en {oferta_format_num(r['preum2'],0)} €/m² de mitjana.
    """


def _oferta_compta(n, singular, plural):
    return f"{oferta_format_num(n, 0)} {singular if n == 1 else plural}"


def oferta_text_resum_mun_dis(df_hab, geo, columna_geo, edicio):
    df = df_hab[df_hab[columna_geo] == geo].copy()
    r = oferta_resum_basic(df)
    plur = (df["TIPOG"] == "Habitatges plurifamiliars").sum()
    unif = (df["TIPOG"] == "Habitatges unifamiliars").sum()
    return f"""
    <p>
    {"L'any" if OFERTA_ES_1S else "El"} {edicio}, {geo} registra {_oferta_compta(r['unitats'], 'habitatge únic', 'habitatges únics')} en oferta.
    La superfície útil mitjana és de {oferta_format_num(r['superficie'],1)} m², el preu mitjà és de {oferta_format_num(r['preu'],0)} € i el preu per m² útil és de {oferta_format_num(r['preum2'],0)} €/m².
    La mostra inclou {_oferta_compta(plur, 'habitatge plurifamiliar', 'habitatges plurifamiliars')} i {_oferta_compta(unif, 'habitatge unifamiliar', 'habitatges unifamiliars')}.
    </p>
    """


def oferta_filedownload(df, filename):
    from openpyxl.styles import Font, PatternFill, Alignment, Border
    from openpyxl.utils import get_column_letter

    header_rows = getattr(df.columns, "nlevels", 1)
    sheet_name = re.sub(r'[\\/*?:\[\]]', "_", filename.rsplit(".", 1)[0])[:31] or "Dades"

    BRAND_FILL = PatternFill(start_color="C1571E", end_color="C1571E", fill_type="solid")
    BRAND_FONT = Font(color="FFFFFF", bold=True)
    ZEBRA_FILL = PatternFill(start_color="E3A94C", end_color="E3A94C", fill_type="solid")
    WHITE_FILL = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
    CENTER = Alignment(horizontal="center", vertical="center")
    NO_BORDER = Border()

    towrite = io.BytesIO()
    with pd.ExcelWriter(towrite, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=sheet_name, index=True, header=True)
        ws = writer.sheets[sheet_name]
        if header_rows > 1 and all(ws.cell(header_rows + 1, c).value is None for c in range(2, ws.max_column + 1)):
            ws.cell(header_rows, 1).value = df.index.name
            ws.delete_rows(header_rows + 1, 1)
        data_start = header_rows + 1
        for row in ws.iter_rows(min_row=1, max_row=header_rows):
            for cell in row:
                cell.fill = BRAND_FILL
                cell.font = BRAND_FONT
        for row in ws.iter_rows(min_row=data_start, max_row=ws.max_row, min_col=1, max_col=1):
            for cell in row:
                cell.fill = BRAND_FILL
                cell.font = BRAND_FONT
        for row_idx in range(data_start, ws.max_row + 1):
            for col_idx in range(2, ws.max_column + 1):
                cell = ws.cell(row_idx, col_idx)
                if isinstance(cell.value, (int, float)):
                    camp = str(ws.cell(header_rows, col_idx).value)
                    cell.number_format = "#,##0.0" if camp.startswith("Superfície") else "#,##0"
                cell.fill = ZEBRA_FILL if (row_idx - data_start) % 2 == 1 else WHITE_FILL
        for row in ws.iter_rows(min_row=1, max_row=ws.max_row):
            for cell in row:
                cell.alignment = CENTER
                cell.border = NO_BORDER
        for col_idx in range(1, ws.max_column + 1):
            letter = get_column_letter(col_idx)
            max_len = max((len(str(ws.cell(r, col_idx).value)) for r in range(1, ws.max_row + 1) if ws.cell(r, col_idx).value is not None), default=8)
            ws.column_dimensions[letter].width = min(max(max_len + 2, 10), 40)
        ws.freeze_panes = f"B{data_start}"
    towrite.seek(0)
    b64 = base64.b64encode(towrite.read()).decode("latin-1")
    return f'''<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="{filename}">
    <button class="download-button">Descarregar</button></a>'''


# ========== NOMBRE DE PROMOCIONS (font independent) ==========
# Cada promoció es compta una vegada dins la seva edició. Agreguem les dues
# fonts per separat per no multiplicar habitatges ni alterar les mitjanes.

OFERTA_PROMOCIONS_CAMPS_NECESSARIS = [
    "period_id", "development_id", "province", "cod_amb", "nom_amb",
    "municipality_id", "municipality",
]


def _oferta_promocions_netejar_text(serie):
    """Buit, "None", "nan" i "<NA>" com a NA real -- mai com a text literal a la taula."""
    return (serie.astype("string").str.strip()
                 .replace({"": pd.NA, "None": pd.NA, "nan": pd.NA, "<NA>": pd.NA}))


def _oferta_promocions_signatura():
    """Ruta, mtime i mida del JSON de promocions com a arguments explícits (en lloc
    d'un `_ruta` amb prefix "_"), perquè @st.cache_data invalidi la cache quan el
    contingut del fitxer canviï -- no només quan canviï el nom."""
    path = Path(DATA_FILE_ATLAS_PROMOCIONS)
    if not path.exists():
        return None
    info = path.stat()
    return (str(path), info.st_mtime_ns, info.st_size)


@st.cache_data(show_spinner=False)
def oferta_carregar_promocions(ruta, mtime_ns, mida):
    """Carrega i valida el JSON de promocions. Retorna (df, None) si la font és
    utilitzable o (None, "motiu") si no ho és -- mai un DataFrame buit disfressat
    d'un recompte real de zero promocions."""
    try:
        registres = json.loads(Path(ruta).read_text(encoding="utf-8-sig"))
    except Exception as e:
        return None, f"No s'ha pogut llegir {ruta}: {e}"
    if not isinstance(registres, list) or not registres:
        return None, f"{ruta} no és una llista de registres."

    df = pd.DataFrame.from_records(registres)
    faltants = [c for c in OFERTA_PROMOCIONS_CAMPS_NECESSARIS if c not in df.columns]
    if faltants:
        return None, "Falten columnes a la font de promocions: " + ", ".join(faltants)

    for camp in OFERTA_PROMOCIONS_CAMPS_NECESSARIS:
        df[camp] = _oferta_promocions_netejar_text(df[camp])

    # Format explícit "AAAA_H1"/"AAAA_H2" i només els períodes admesos (OFERTA_PERIODES,
    # la mateixa llista que ja fa servir la font d'habitatges). Un period_id amb un altre
    # format o no admès es descarta aquí -- mai s'assigna per defecte a l'any en curs.
    format_ok = df["period_id"].astype("string").str.match(r"^\d{4}_H[12]$", na=False)
    df = df[format_ok & df["period_id"].isin(OFERTA_PERIODES)].copy()
    if df.empty:
        return None, "Cap fila de promocions amb un period_id admès."

    obligatoris = ["period_id", "development_id", "province", "cod_amb", "nom_amb"]
    buits = df[obligatoris].isna().any(axis=1)
    if buits.any():
        return None, f"{int(buits.sum())} files de promocions amb camps obligatoris buits."

    claus = list(zip(df["period_id"], df["development_id"]))
    if len(claus) != len(set(claus)):
        return None, "development_id duplicat dins d'un mateix period_id."

    # Un cod_amb ha de portar sempre el mateix nom_amb -- si no, agregar per nom no
    # tindria garanties.
    incoherent = df.groupby("cod_amb")["nom_amb"].nunique()
    if (incoherent > 1).any():
        noms = ", ".join(incoherent[incoherent > 1].index.astype(str))
        return None, f"cod_amb amb més d'un nom_amb: {noms}"

    df["Període"] = df["period_id"].map(OFERTA_PERIODES)
    return df, None


def oferta_promocions_disponibles():
    """Punt d'entrada per a la resta de l'app: (df, None) si tot bé, (None, "motiu")
    si la font de promocions no es pot fer servir. La resta de l'Estudi d'Oferta
    (habitatges) ha de seguir funcionant igualment si això falla."""
    signatura = _oferta_promocions_signatura()
    if signatura is None:
        return None, f"No es troba {DATA_FILE_ATLAS_PROMOCIONS}."
    return oferta_carregar_promocions(*signatura)


@st.cache_data(show_spinner=False)
def oferta_construir_df_promocions(df):
    """Agregat pur de promocions: Període, Nivell, GEO,
    Nombre_promocions. Només Catalunya, províncies i àmbits
    territorials -- sense desglossament municipal ni per tipologia (decisió tancada,
    vegeu el .md): una promoció pot barrejar unifamiliar i plurifamiliar."""
    files = []
    nivells = [
        ("Catalunya", lambda d: pd.Series("Catalunya", index=d.index)),
        ("Províncies", lambda d: d["province"]),
        ("Àmbits territorials", lambda d: d["nom_amb"]),
    ]
    for edicio, d_periode in df.groupby("Període"):
        for nom_nivell, func_geo in nivells:
            for geo, grup in d_periode.groupby(func_geo(d_periode)):
                files.append({
                    "Període": edicio,
                    "Nivell": nom_nivell, "GEO": geo,
                    "Nombre_promocions": int(grup["development_id"].nunique()),
                })
    return pd.DataFrame(files)


def oferta_integrar_promocions(taula_habitatges, df_promocions, nivell, geo, periodes_visibles):
    """Afegeix el bloc PROMOCIONS (nombre de promocions) davant de les columnes
    d'habitatges de `taula_habitatges` (sortida de oferta_taula_comparativa), sense
    mutar-la. No fa cap `merge` en cru amb habitatges: `df_promocions` ja ve agregat
    per Nivell/GEO/Període (oferta_construir_df_promocions) i aquí només es filtra,
    s'alinea per Període -- mai per posició -- i es concatena."""
    geo_valor = "Catalunya" if geo is None else geo
    sub = df_promocions[
        (df_promocions["Nivell"] == nivell)
        & (df_promocions["GEO"] == geo_valor)
        & (df_promocions["Període"].isin(periodes_visibles))
    ]
    claus = list(zip(sub["Nivell"], sub["GEO"], sub["Període"]))
    if len(claus) != len(set(claus)):
        raise ValueError(f"Clau Nivell/GEO/Període duplicada a promocions per a {nivell}/{geo_valor}.")

    nombre = sub.set_index("Període")["Nombre_promocions"].reindex(taula_habitatges.index)

    bloc = pd.DataFrame({
        ("PROMOCIONS", "Nombre de promocions"): nombre,
    }, index=taula_habitatges.index)
    bloc.columns = pd.MultiIndex.from_tuples(bloc.columns)
    return pd.concat([bloc, taula_habitatges], axis=1)


@st.cache_data(show_spinner=False)
def oferta_construir_df_final(df):
    filas = []
    variables = [
        ("Unitats", "Unitats"),
        ("Superfície mitjana (m² útils)", "m² útils"),
        ("Preu mitjà de venda de l'habitatge (€)", "€"),
        ("Preu de venda per m² útil (€)", "€/m² útil"),
    ]
    nivells = [
        ("Catalunya", lambda d: pd.Series("Catalunya", index=d.index), None),
        ("Províncies", lambda d: d["PROVINCIA"], None),
        ("Àmbits territorials", lambda d: d["TERRITORI"], None),
        ("Municipis", lambda d: d["Municipi"], "CODIMUN"),
        ("Districtes de Barcelona", lambda d: d["Nom DIST"], None),
    ]
    tipologies = {
        "TOTAL HABITATGES": None,
        "HABITATGES PLURIFAMILIARS": "Habitatges plurifamiliars",
        "HABITATGES UNIFAMILIARS": "Habitatges unifamiliars",
    }
    for edicio, d_periode in df.groupby("Període"):
        for nom_nivell, func_geo, col_codi in nivells:
            d_periode["_GEO"] = func_geo(d_periode)
            if nom_nivell == "Districtes de Barcelona":
                d_nivell_base = d_periode[(d_periode["Municipi"] == "Barcelona") & d_periode["_GEO"].notna()].copy()
            else:
                d_nivell_base = d_periode[d_periode["_GEO"].notna()].copy()
            for tipologia_label, tipologia_filtre in tipologies.items():
                d_tipus = d_nivell_base.copy() if tipologia_filtre is None else d_nivell_base[d_nivell_base["TIPOG"] == tipologia_filtre].copy()
                if d_tipus.empty:
                    continue
                for geo, grup in d_tipus.groupby("_GEO", dropna=False):
                    codiine = pd.NA
                    if col_codi is not None and col_codi in grup.columns:
                        valors_codi = grup[col_codi].dropna().unique()
                        codiine = valors_codi[0] if len(valors_codi) else pd.NA
                    valors = {
                        "Unitats": len(grup),
                        "Superfície mitjana (m² útils)": oferta_mitjana(grup["Superfície útil"]),
                        "Preu mitjà de venda de l'habitatge (€)": oferta_mitjana(grup["Preu mitjà"]),
                        "Preu de venda per m² útil (€)": oferta_mitjana(grup["Preu m2 útil"]),
                    }
                    for variable, unitats in variables:
                        filas.append({
                            "Període": edicio, "Nivell": nom_nivell, "GEO": geo,
                            "Tipologia": tipologia_label, "Variable": variable,
                            "Valor": valors[variable], "Unitats": unitats, "codiine": codiine,
                        })
    return pd.DataFrame(filas)


@st.cache_data(show_spinner=False)
def oferta_grafic_provincies(df_prom):
    provprom_map = df_prom[["PROVINCIA"]].value_counts().reset_index()
    provprom_map.columns = ["PROVINCIA", "Habitatges"]
    fig = px.bar(provprom_map.sort_values("Habitatges"), x="Habitatges", y="PROVINCIA", orientation="h", labels={"PROVINCIA": "Província", "Habitatges": "Habitatges en oferta"})
    fig.update_traces(marker=dict(color=OFERTA_COLOR_BARRES))
    return oferta_preparar_fig(fig)


@st.cache_data(show_spinner=False)
def oferta_grafic_top_municipis(df_hab, top=20):
    dades = df_hab["Municipi"].value_counts().head(top).sort_values().reset_index()
    dades.columns = ["Municipi", "Habitatges en oferta"]
    fig = px.bar(dades, x="Habitatges en oferta", y="Municipi", orientation="h")
    fig.update_traces(marker=dict(color=OFERTA_COLOR_BARRES))
    return oferta_preparar_fig(fig)


def _oferta_codi_provincia(codi_municipi):
    if pd.isna(codi_municipi):
        return pd.NA
    return str(int(codi_municipi)).zfill(5)[:2]


def _oferta_nom_provincia(codi_municipi):
    return {"08": "Barcelona", "17": "Girona", "25": "Lleida", "43": "Tarragona"}.get(_oferta_codi_provincia(codi_municipi), pd.NA)


def _oferta_fig_mapa_oferta(gdf, locations, z, customdata, hovertemplate, zoom=6.35):
    # go.Choroplethmapbox, no go.Choroplethmap: Streamlit 1.37 (producció) porta un plotly.js anterior al 2.35 i no sap dibuixar
    # el trace "choroplethmap", així que el mapa quedaria en blanc. Amb plotly >= 5.24 (p. ex. el de l'ordinador de desenvolupament)
    # Python avisa a la consola que Choroplethmapbox és obsolet; s'amaga només aquest avís, perquè surt a cada mapa i no és cap error.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, message=r".*choroplethmapbox.*")
        trace = go.Choroplethmapbox(
            geojson=gdf.__geo_interface__,
            locations=locations,
            z=z,
            featureidkey="properties._map_id",
            colorscale=[[0, OFERTA_COLOR_CLAR], [1, OFERTA_COLOR_FOSC]],
            marker_opacity=0.82,
            marker_line_width=0.35,
            customdata=customdata,
            hovertemplate=hovertemplate,
            zmin=0,
        )
    fig = go.Figure(trace)
    fig.update_layout(
        title=dict(text=""),  # evita que st_plotly_chart (que fixa title.font sense text) mostri "undefined"
        # "white-bg" + capa ràster pròpia: és la manera d'usar un mapa base propi sense
        # token de Mapbox. Abans era mapbox_style="carto-positron", que ara arriba amb
        # la marca d'aigua "API KEY REQUIRED" de CARTO (vegeu TILES_CLAR).
        mapbox_style="white-bg",
        mapbox_layers=[{
            "below": "traces",
            "sourcetype": "raster",
            "sourceattribution": TILES_ATRIBUCIO,
            "source": [TILES_CLAR],
        }],
        mapbox_zoom=zoom,
        mapbox_center={"lat": 41.65, "lon": 1.55},
        margin=dict(l=0, r=0, t=0, b=0),
        height=440,
    )
    return oferta_preparar_fig(fig)


@st.cache_data(show_spinner=False)
def oferta_mapa_municipal_oferta(df_hab, _shp):
    if _shp is None:
        return oferta_fig_no_disponible("Mapa municipal", "No s'ha trobat la geometria municipal.")
    shp = _shp.copy()
    shp["_map_id"] = shp["municipi"].astype(str)
    recompte = df_hab.groupby("CODIMUN").size().reset_index(name="Habitatges")
    recompte["municipi"] = pd.to_numeric(recompte["CODIMUN"], errors="coerce").astype("Int64")
    mapa = shp.merge(recompte[["municipi", "Habitatges"]], on="municipi", how="left")
    mapa["Habitatges"] = pd.to_numeric(mapa["Habitatges"], errors="coerce")
    mapa["Habitatges_txt"] = mapa["Habitatges"].map(lambda x: oferta_format_catala(x) if pd.notna(x) else "")
    customdata = np.stack([mapa["nom_muni"].fillna("n.d."), mapa["Habitatges_txt"]], axis=-1)
    return _oferta_fig_mapa_oferta(mapa, locations=mapa["_map_id"], z=mapa["Habitatges"], customdata=customdata, hovertemplate="<b>%{customdata[0]}</b><br>Habitatges en oferta: %{customdata[1]}<extra></extra>", zoom=6.35)


@st.cache_data(show_spinner=False)
def oferta_mapa_provincial_oferta(df_hab, _shp):
    if _shp is None:
        return oferta_fig_no_disponible("Mapa provincial", "No s'ha trobat la geometria municipal.")
    shp = _shp.copy()
    shp["PROVINCIA"] = shp["municipi"].apply(_oferta_nom_provincia)
    shp = shp.dropna(subset=["PROVINCIA"])
    prov = shp.dissolve(by="PROVINCIA", as_index=False)[["PROVINCIA", "geometry"]]
    prov["_map_id"] = prov["PROVINCIA"]
    recompte = df_hab["PROVINCIA"].value_counts().reset_index()
    recompte.columns = ["PROVINCIA", "Habitatges"]
    mapa = prov.merge(recompte, on="PROVINCIA", how="left")
    mapa["Habitatges"] = pd.to_numeric(mapa["Habitatges"], errors="coerce")
    mapa["Habitatges_txt"] = mapa["Habitatges"].map(lambda x: oferta_format_catala(x) if pd.notna(x) else "")
    customdata = np.stack([mapa["PROVINCIA"], mapa["Habitatges_txt"]], axis=-1)
    return _oferta_fig_mapa_oferta(mapa, locations=mapa["_map_id"], z=mapa["Habitatges"], customdata=customdata, hovertemplate="<b>%{customdata[0]}</b><br>Habitatges en oferta: %{customdata[1]}<extra></extra>", zoom=6.15)


def oferta_recomptes_fitxa(df, bloc):
    """Les categories reparteixen la mostra. Les mencions es compten independentment."""
    if bloc in OFERTA_MENCIONS:
        return {nom: int(df[camp].eq(1).sum()) for camp, nom in OFERTA_MENCIONS[bloc].items()}
    camp, etiquetes = OFERTA_CATEGORIES[bloc]
    valors = df[camp].value_counts()
    resultat = {nom: int(valors.get(codi, 0)) for codi, nom in etiquetes.items()}
    desconeguts = len(df) - sum(resultat.values())
    if desconeguts:
        resultat["No consta"] = resultat.get("No consta", 0) + desconeguts
    return resultat


def oferta_bloc_informat(bloc, semestre):
    """Si la base d'aquest semestre porta la dada del bloc. Es mira amb tot Catalunya: que una zona no en tingui cap no vol dir que falti."""
    camps = list(OFERTA_MENCIONS[bloc]) if bloc in OFERTA_MENCIONS else [OFERTA_CATEGORIES[bloc][0]]
    return bool(semestre[camps].notna().to_numpy().any())


def oferta_preus_places(df):
    preus = df.loc[df["aparcamiento"].eq("Aparte, con precio"), "precio_plaza_aparte"]
    return preus[preus > 0]


# Com es dibuixa cada bloc de la descripció de l'oferta: "donut" (parts d'un tot), "barres" (rànquing), "columnes" (categories amb ordre
# natural) o, per a l'energia, columnes amb una rampa de color.
OFERTA_GRAFICS = {
    "Tipologia": "donut", "Espais exteriors": "barres", "Dormitoris": "columnes", "Banys i lavabos": "columnes",
    "Aparcament": "donut", "Tipus de calefacció": "barres", "Qualificació energètica": "columnes",
    "Climatització i energia": "barres", "Equipaments": "barres", "Interior i acabats": "barres",
    "Tipus d'edifici": "barres", "Estat de l'obra": "donut", "Obra nova o rehabilitació": "barres", "Qui anuncia l'habitatge": "donut",
}
OFERTA_TITOLS_BLOC = {
    "Tipologia": "Tipologia d'habitatge",
    "Espais exteriors": "Terrassa i balcó",
    "Dormitoris": "Habitatges segons el nombre de dormitoris",
    "Banys i lavabos": "Habitatges segons el nombre de banys",
    "Aparcament": "Plaça d'aparcament",
    "Tipus de calefacció": "Tipus de calefacció",
    "Qualificació energètica": "Qualificació energètica",
    "Climatització i energia": "Climatització i energia (% d'anuncis que ho indiquen)",
    "Equipaments": "Equipaments de l'edifici (% d'anuncis que ho indiquen)",
    "Interior i acabats": "Interior i acabats (% d'anuncis que ho indiquen)",
    "Tipus d'edifici": "Tipus d'edifici",
    "Estat de l'obra": "Estat de l'obra",
    "Obra nova o rehabilitació": "Obra nova o rehabilitació",
    "Qui anuncia l'habitatge": "Qui anuncia l'habitatge",
}
OFERTA_ORDRE_NATURAL = ("Dormitoris", "Banys i lavabos", "Qualificació energètica")
OFERTA_COLORS_TIPOLOGIA = {
    "Plurifamiliar": COLOR_VERD, "Unifamiliar adossat o aparellat": COLOR_DAURAT,
    "Unifamiliar aïllat": COLOR_TERRACOTA, "Unifamiliar sense especificar": COLOR_VIOLETA,
}
OFERTA_COLORS_ENERGIA = dict(zip("ABCDEFG", RAMPA_TERRACOTA + ["#4A1E0A"]), **{"En tràmit": COLOR_BLAU})


def oferta_files_bloc(bloc, actual, anterior):
    """Files d'un bloc, en l'ordre en què es dibuixen: nombre i % d'habitatges (o d'anuncis) i canvi en punts percentuals respecte
    del semestre equivalent, si hi ha base anterior. Les categories sense cap habitatge no es dibuixen."""
    n, n_ant = len(actual), len(anterior)
    ara = oferta_recomptes_fitxa(actual, bloc)
    abans = oferta_recomptes_fitxa(anterior, bloc) if n_ant else {}
    sense_base = {nom for camp, nom in OFERTA_MENCIONS.get(bloc, {}).items() if anterior[camp].isna().all()}
    noms = list(dict.fromkeys([*ara, *abans]))
    if bloc not in OFERTA_ORDRE_NATURAL:
        noms.sort(key=lambda nom: (nom == "No consta", -ara.get(nom, 0)))
    files = []
    for nom in noms:
        total = ara.get(nom, 0)
        if not total:
            continue
        pct = 100 * total / n
        canvi = round(pct - 100 * abans.get(nom, 0) / n_ant, 1) or 0 if n_ant and nom not in sense_base else None
        files.append({"nom": nom, "n": total, "pct": pct, "canvi": canvi})
    return files


def oferta_hover_fila(fila, unitat, referencia):
    text = f"<b>{html.escape(fila['nom'])}</b><br>{oferta_format_num(fila['n'], 0)} {unitat} · {oferta_format_num(fila['pct'], 1)} %"
    if fila["canvi"] is not None and referencia:
        signe = "+" if fila["canvi"] > 0 else ""
        text += f"<br>Respecte del {referencia}: {signe}{oferta_format_num(fila['canvi'], 1)} p.p."
    return text


def oferta_colors_bloc(bloc, files):
    """Un color per fila: «No consta» sempre en gris (és el que no se sap, no una categoria més)."""
    colors, seguent = [], 0
    for fila in files:
        nom = fila["nom"]
        if nom == "No consta":
            colors.append(COLOR_CONTEXT)
        elif bloc == "Tipologia":
            colors.append(OFERTA_COLORS_TIPOLOGIA.get(nom, COLOR_BLAU))
        elif bloc == "Qualificació energètica":
            colors.append(OFERTA_COLORS_ENERGIA.get(nom, COLOR_CONTEXT))
        elif OFERTA_GRAFICS.get(bloc) == "donut":
            colors.append(PLOTLY_PALETTE[seguent % len(PLOTLY_PALETTE)])
            seguent += 1
        else:
            colors.append(OFERTA_COLOR_BARRES)
    return colors


def oferta_grafic_bloc(bloc, actual, anterior, referencia):
    files = oferta_files_bloc(bloc, actual, anterior)
    if not files:
        return None
    tipus = OFERTA_GRAFICS[bloc]
    unitat = "anuncis" if bloc in OFERTA_MENCIONS else "habitatges"
    colors = oferta_colors_bloc(bloc, files)
    hovers = [oferta_hover_fila(f, unitat, referencia) for f in files]
    noms = [f["nom"] for f in files]
    percentatges = [f["pct"] for f in files]
    etiquetes = [f"{oferta_format_num(p, 1)} %" for p in percentatges]
    if tipus == "donut":
        fig = go.Figure(go.Pie(
            labels=noms, values=[f["n"] for f in files], hole=0.58, sort=False, marker=dict(colors=colors),
            textinfo="percent", textposition="inside", insidetextorientation="horizontal", hovertext=hovers, hoverinfo="text",
            domain=dict(x=[0, 0.58], y=[0, 1]),
        ))
        fig.add_annotation(text=f"<b>{oferta_format_num(len(actual), 0)}</b><br>habitatges", x=0.29, xanchor="center", y=0.5, xref="paper", yref="paper",
                           showarrow=False, font=dict(size=13))
        fig = oferta_preparar_fig(fig)
        fig.update_layout(height=320, separators=",.", showlegend=True, margin=dict(t=10, b=10, l=10, r=10),
                          legend=dict(orientation="v", x=0.62, y=0.5, yanchor="middle", font=dict(size=12)),
                          uniformtext=dict(minsize=10, mode="hide"))
        return fig
    if tipus == "columnes":
        fig = go.Figure(go.Bar(x=noms, y=percentatges, marker_color=colors, text=etiquetes, textposition="outside", cliponaxis=False,
                               hovertext=hovers, hoverinfo="text"))
        fig = oferta_preparar_fig(fig)
        fig.update_layout(height=320, separators=",.", showlegend=False, bargap=0.3, margin=dict(t=26, b=10, l=10, r=10))
        fig.update_xaxes(title=None, type="category", categoryorder="array", categoryarray=noms)
        fig.update_yaxes(title=None, visible=False, rangemode="tozero")
        return fig
    fig = go.Figure(go.Bar(x=percentatges, y=noms, orientation="h", marker_color=colors, text=etiquetes, textposition="outside",
                           cliponaxis=False, hovertext=hovers, hoverinfo="text"))
    fig = oferta_preparar_fig(fig)
    fig.update_layout(height=max(220, 52 * len(files) + 40), separators=",.", showlegend=False, bargap=0.35,
                      margin=dict(t=10, b=10, l=10, r=70))
    fig.update_yaxes(title=None, autorange="reversed", automargin=True)
    fig.update_xaxes(title=None, visible=False, rangemode="tozero")
    return fig


def oferta_grafic_cuina(actual):
    """Distribució de la cuina i placa de cocció: dues barres al 100 % amb la part que no consta en gris."""
    n = len(actual)
    files = (("Distribució", "Distribució de la cuina", {"Oberta o americana": COLOR_TERRACOTA, "Estàndard": COLOR_BLAU}),
             ("Placa de cocció", "Placa de cocció", {"Inducció": COLOR_VERD, "Vitroceràmica": COLOR_DAURAT, "Gas": COLOR_VIOLETA, "Altres": COLOR_ROSA}))
    fig = go.Figure()
    vistos = set()
    for etiqueta, bloc, colors in files:
        recomptes = oferta_recomptes_fitxa(actual, bloc)
        for nom, color in {**colors, "No consta": COLOR_CONTEXT}.items():
            total = recomptes.get(nom, 0)
            if not total:
                continue
            pct = 100 * total / n
            fig.add_bar(
                y=[etiqueta], x=[pct], orientation="h", name=nom, marker_color=color, legendgroup=nom, showlegend=nom not in vistos,
                text=f"{oferta_format_num(pct, 1)} %" if pct >= 7 else "", textposition="inside", insidetextanchor="middle",
                hovertext=f"<b>{nom}</b><br>{oferta_format_num(total, 0)} habitatges · {oferta_format_num(pct, 1)} %", hoverinfo="text",
            )
            vistos.add(nom)
    fig = oferta_preparar_fig(fig)
    fig.update_layout(height=250, barmode="stack", separators=",.", bargap=0.45, margin=dict(t=10, b=10, l=10, r=10),
                      legend=dict(orientation="h", x=0, y=-0.08, yanchor="top", font=dict(size=12)))
    fig.update_yaxes(title=None, autorange="reversed", automargin=True)
    fig.update_xaxes(title=None, visible=False, range=[0, 100])
    return fig


def oferta_grafic_matriu(actual):
    """Dormitoris i banys combinats (nombre d'habitatges): mapa de calor en lloc de la taula desplegable."""
    ordre_dorm = [codi for codi, _ in OFERTA_DORMITORIS]
    noms_dorm = [("Sense dormitoris" if nom == "Sense" else f"{nom} dorm.") for _, nom in OFERTA_DORMITORIS]
    noms_banys = ["Sense banys", "1 bany", "2 banys", "3 banys", "4 o més"]
    taula = pd.crosstab(actual["Total dormitoris_cat"], actual["banys_grup"]).reindex(index=ordre_dorm, columns=range(5), fill_value=0)
    taula.index, taula.columns = noms_dorm, noms_banys
    taula = taula.loc[taula.sum(axis=1) > 0, taula.sum(axis=0) > 0]   # només les files i columnes que tenen algun habitatge
    z = taula.to_numpy().astype(float)
    z[z == 0] = np.nan
    fig = go.Figure(go.Heatmap(
        z=z, x=list(taula.columns), y=list(taula.index), colorscale=[[0, "#F6E3D3"], [1, COLOR_TERRACOTA]], showscale=False, xgap=3, ygap=3,
        text=[["" if np.isnan(v) else oferta_format_num(v, 0) for v in fila] for fila in z], texttemplate="%{text}",
        hovertemplate="%{y} · %{x}<br>%{text} habitatges<extra></extra>",
    ))
    fig = oferta_preparar_fig(fig)
    fig.update_layout(height=320, separators=",.", margin=dict(t=10, b=10, l=10, r=10))
    fig.update_yaxes(title=None, autorange="reversed", automargin=True)
    fig.update_xaxes(title=None, side="top")
    return fig


def oferta_mostra_descripcio(totes, columna, geo, edicio, triats):
    """Descripció de l'oferta d'un territori i semestre: gràfics (donuts, columnes, barres i mapa de calor) en lloc de taules.
    La variació respecte del semestre equivalent (en punts percentuals) surt en passar el cursor per cada part."""
    apartats = [a for a in OFERTA_BLOCS if a in triats]
    if not apartats:
        return
    zona = oferta_filtra_geo(totes, columna, geo)
    actual = zona.loc[zona["Període"] == edicio]
    if actual.empty:
        st.info(f"No hi ha oferta a {geo} a l'edició {edicio}.")
        return
    referencia = oferta_periode_referencia(edicio)
    anterior = zona.loc[zona["Període"] == referencia] if referencia else zona.iloc[:0]
    n = len(actual)
    base = f"{edicio} · {'1 habitatge' if n == 1 else oferta_format_num(n, 0) + ' habitatges'}"
    if referencia:
        base += f"  ·  variació respecte del {referencia} en passar el cursor"

    semestre = totes.loc[totes["Període"] == edicio]

    def _bloc(bloc):
        titol = OFERTA_TITOLS_BLOC[bloc]
        fig = oferta_grafic_bloc(bloc, actual, anterior, referencia)
        oferta_mostra(titol, fig if fig is not None else oferta_fig_no_disponible(titol, "Cap anunci ho indica."))

    def _matriu():
        oferta_mostra("Dormitoris i banys combinats (nombre d'habitatges)", oferta_grafic_matriu(actual))

    def _cuina():
        oferta_mostra("Distribució de la cuina i placa de cocció", oferta_grafic_cuina(actual))

    def _aparcament():
        _bloc("Aparcament")
        preus = oferta_preus_places(actual)
        if not preus.empty:
            st.caption(f"Preu mitjà de la plaça que es ven a part: {oferta_format_num(preus.mean(), 0)} € · {oferta_format_num(len(preus), 0)} habitatges")

    propis = {"Distribució de la cuina": _cuina, "Aparcament": _aparcament}   # la resta de blocs es pinten amb _bloc

    def _pinta(blocs):
        """De dos en dos, només els que tenen dades a la base del semestre; l'últim, si queda sol, a tota l'amplada."""
        pintors = [_matriu if bloc is None else propis.get(bloc, lambda b=bloc: _bloc(b))
                   for bloc in blocs if bloc is None or oferta_bloc_informat(bloc, semestre)]
        for i in range(0, len(pintors), 2):
            fila = pintors[i:i + 2]
            for espai, pintor in zip(st.columns(len(fila)), fila):
                with espai:
                    pintor()

    for apartat in apartats:
        st.caption(base)
        if apartat == OFERTA_COM_ES:
            _pinta(["Tipologia", "Espais exteriors", "Dormitoris", "Banys i lavabos", None, "Distribució de la cuina",   # None: dormitoris × banys
                    "Tipus d'edifici", "Estat de l'obra", "Obra nova o rehabilitació", "Qui anuncia l'habitatge"])
        else:
            _pinta(["Aparcament", "Tipus de calefacció", "Climatització i energia", "Qualificació energètica", "Equipaments", "Interior i acabats"])


# Tipologies: (clau de la taula històrica, nom, color de l'app, valor de TIPOG)
OFERTA_TIPUS = (
    ("HABITATGES PLURIFAMILIARS", "Plurifamiliars", COLOR_VERD, "Habitatges plurifamiliars"),
    ("HABITATGES UNIFAMILIARS", "Unifamiliars", COLOR_DAURAT, "Habitatges unifamiliars"),
)

# (títol de la targeta, variable de la font, decimals, unitat, títol del gràfic d'evolució)
OFERTA_INDICADORS = [
    ("Habitatges en oferta", "Unitats", 0, "", "Habitatges en oferta"),
    ("Preu mitjà per m² útil", "Preu de venda per m² útil (€)", 0, " €/m²", "Preu mitjà per m² útil (€/m²)"),
    ("Preu mitjà de l'habitatge", "Preu mitjà de venda de l'habitatge (€)", 0, " €", "Preu mitjà de l'habitatge (€)"),
    ("Superfície útil mitjana", "Superfície mitjana (m² útils)", 1, " m²", "Superfície útil mitjana (m²)"),
]
# Agrupació de les targetes (total + parts), amb el format de la resta de l'app (vegeu targetes_agrupades).
OFERTA_PANELLS = [
    (titol, [(f"{titol} · {nom}", nom) for _, nom, _, _ in OFERTA_TIPUS], titol == "Habitatges en oferta")
    for titol, _, _, _, _ in OFERTA_INDICADORS
]
OFERTA_DORMITORIS = [("0D", "Sense"), ("1D", "1"), ("2D", "2"), ("3D", "3"), ("4+D", "4 o més")]


def oferta_valor_historic(historic, tipologia, variable, periode):
    """Valor d'una cel·la de la taula històrica; None si no n'hi ha (o és 0, que a l'Atlas vol dir «sense oferta»)."""
    try:
        valor = pd.to_numeric(historic[(tipologia, variable)].get(periode), errors="coerce")
    except KeyError:
        return None
    return float(valor) if pd.notna(valor) and valor > 0 else None


def oferta_periode_referencia(edicio):
    """El semestre equivalent de l'any anterior, si hi és; None si no (llavors no es mostra cap variació)."""
    comparables = oferta_comparables(edicio)
    return comparables[0] if len(comparables) == 2 else None


def oferta_targetes_catalunya(historic, edicio):
    """Quatre targetes (habitatges, preu per m², preu i superfície) i una de promocions, amb el desglossament plurifamiliar i
    unifamiliar i la variació respecte del mateix semestre de l'any anterior (només si existeix)."""
    referencia = oferta_periode_referencia(edicio)

    def _targeta(titol, tipologia, variable, decimals, unitat):
        actual = oferta_valor_historic(historic, tipologia, variable, edicio)
        if actual is None:
            return
        anterior = oferta_valor_historic(historic, tipologia, variable, referencia) if referencia else None
        delta = None
        if anterior is not None:
            delta = f"{(actual / anterior - 1) * 100:+.1f}%"
            _PERIODES_TARGETA["variacio"] = f"vs {referencia}"
        st_metric(label=titol, value=f"{actual:,.{decimals}f}{unitat}", delta=delta)

    with targetes_agrupades(OFERTA_PANELLS):
        for titol, variable, decimals, unitat, _ in OFERTA_INDICADORS:
            _targeta(titol, "TOTAL HABITATGES", variable, decimals, unitat)
            for tipologia, nom, _, _ in OFERTA_TIPUS:
                _targeta(f"{titol} · {nom}", tipologia, variable, decimals, unitat)
        _targeta("Promocions en oferta", "PROMOCIONS", "Nombre de promocions", 0, "")


def oferta_llegenda(elements):
    """Llegenda única d'un bloc de gràfics: [(color, nom, "barra"|"linia")]."""
    peces = "".join(
        f'<span class="oferta-llegenda-peca"><i class="{"linia" if tipus == "linia" else "barra"}" style="background:{color}"></i>{nom}</span>'
        for color, nom, tipus in elements
    )
    st.markdown(f'<div class="oferta-llegenda">{peces}</div>', unsafe_allow_html=True)


def oferta_fig_historic(historic, variable, decimals, unitat, edicio, apilat=False):
    """Evolució per semestres: línies (total, plurifamiliars i unifamiliars) o, amb `apilat`, columnes apilades amb el
    total a sobre. El semestre triat es veu més fort que els altres."""
    seleccionat = OFERTA_EDICIONS.index(edicio) if edicio in OFERTA_EDICIONS else None

    def _serie(tipologia):
        return [oferta_valor_historic(historic, tipologia, variable, p) for p in OFERTA_EDICIONS]

    def _text(valors):
        return [oferta_format_num(v, decimals) if v is not None else "" for v in valors]

    fig = go.Figure()
    total = _serie("TOTAL HABITATGES")
    if apilat:
        opacitat = [1 if i == seleccionat else 0.55 for i in range(len(OFERTA_EDICIONS))]
        for tipologia, nom, color, _ in OFERTA_TIPUS:
            valors = _serie(tipologia)
            fig.add_bar(x=OFERTA_EDICIONS, y=valors, name=nom, marker=dict(color=color, opacity=opacitat),
                        hovertext=[f"{p} · {nom}<br>{oferta_format_num(v, decimals)}{unitat}" if v is not None else "" for p, v in zip(OFERTA_EDICIONS, valors)],
                        hoverinfo="text")
        fig.add_scatter(x=OFERTA_EDICIONS, y=[v or 0 for v in total], mode="text", text=_text(total), textposition="top center",
                        showlegend=False, hoverinfo="skip", cliponaxis=False)
        fig.update_layout(barmode="stack", bargap=0.35)
    else:
        for tipologia, nom, color, _ in OFERTA_TIPUS:
            valors = _serie(tipologia)
            fig.add_scatter(x=OFERTA_EDICIONS, y=valors, name=nom, mode="lines+markers", line=dict(color=color, width=2),
                            marker=dict(color=color, size=[10 if i == seleccionat else 6 for i in range(len(OFERTA_EDICIONS))]),
                            hovertext=[f"{p} · {nom}<br>{oferta_format_num(v, decimals)}{unitat}" if v is not None else "" for p, v in zip(OFERTA_EDICIONS, valors)],
                            hoverinfo="text")
        def _posicio(i):
            """L'etiqueta del total va cap al costat on la línia més propera queda més lluny (si no, es tapen)."""
            t = total[i]
            altres = [v for v in (_serie(tip)[i] for tip, _, _, _ in OFERTA_TIPUS) if v is not None and t is not None]
            amunt = min([v - t for v in altres if v >= t], default=float("inf"))
            avall = min([t - v for v in altres if v < t], default=float("inf"))
            return "top center" if amunt >= avall else "bottom center"

        fig.add_scatter(x=OFERTA_EDICIONS, y=total, name="Total", mode="lines+markers+text", text=_text(total),
                        textposition=[_posicio(i) for i in range(len(OFERTA_EDICIONS))],
                        line=dict(color=COLOR_TOTAL, width=3),
                        marker=dict(color=COLOR_TOTAL, size=[12 if i == seleccionat else 7 for i in range(len(OFERTA_EDICIONS))]),
                        hovertext=[f"{p} · Total<br>{oferta_format_num(v, decimals)}{unitat}" if v is not None else "" for p, v in zip(OFERTA_EDICIONS, total)],
                        hoverinfo="text", cliponaxis=False)
    fig = oferta_preparar_fig(fig)
    fig.update_layout(height=300, separators=",.", showlegend=False, margin=dict(t=26, b=10, l=10, r=10))
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=OFERTA_EDICIONS, title=None)
    fig.update_yaxes(title=None, rangemode="tozero" if apilat else "normal", tickformat=",.0f")
    return fig


def oferta_fig_promocions(historic, edicio):
    valors = [oferta_valor_historic(historic, "PROMOCIONS", "Nombre de promocions", p) for p in OFERTA_EDICIONS]
    opacitat = [1 if p == edicio else 0.55 for p in OFERTA_EDICIONS]
    fig = go.Figure(go.Bar(
        x=OFERTA_EDICIONS, y=valors, marker=dict(color=OFERTA_COLOR_BARRES, opacity=opacitat),
        text=[oferta_format_num(v, 0) if v is not None else "" for v in valors], textposition="outside", cliponaxis=False,
        hovertext=[f"{p}<br>{oferta_format_num(v, 0)} promocions" if v is not None else "" for p, v in zip(OFERTA_EDICIONS, valors)],
        hoverinfo="text",
    ))
    fig = oferta_preparar_fig(fig)
    fig.update_layout(height=300, separators=",.", showlegend=False, bargap=0.35, margin=dict(t=26, b=10, l=10, r=10))
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=OFERTA_EDICIONS, title=None)
    fig.update_yaxes(title=None, rangemode="tozero", tickformat=",.0f")
    return fig


def oferta_fig_per_dormitoris(dades, columna, unitat, decimals):
    """Mitjana per nombre de dormitoris: columnes per tipologia i, a sobre, la línia del total."""
    ordre = [codi for codi, _ in OFERTA_DORMITORIS]
    etiquetes = [nom for _, nom in OFERTA_DORMITORIS]

    def _resum(mostra):
        resum = mostra.groupby("Total dormitoris_cat")[columna].agg(["mean", "count"]).reindex(ordre)
        return resum["mean"].tolist(), resum["count"].fillna(0).astype(int).tolist()

    def _hover(nom, mitjanes, recomptes):
        return [f"{nom} · {e} dormitoris<br>{oferta_format_num(m, decimals)}{unitat}<br>{oferta_format_num(n, 0)} habitatges"
                if pd.notna(m) else "" for e, m, n in zip(etiquetes, mitjanes, recomptes)]

    fig = go.Figure()
    for _, nom, color, tipus in OFERTA_TIPUS:
        mitjanes, recomptes = _resum(dades[dades["TIPOG"] == tipus])
        fig.add_bar(x=etiquetes, y=mitjanes, name=nom, marker_color=color, hovertext=_hover(nom, mitjanes, recomptes), hoverinfo="text")
    mitjanes, recomptes = _resum(dades)
    fig.add_scatter(x=etiquetes, y=mitjanes, name="Total", mode="lines+markers", line=dict(color=COLOR_TOTAL, width=2.5),
                    marker=dict(color=COLOR_TOTAL, size=8), hovertext=_hover("Total", mitjanes, recomptes), hoverinfo="text")
    fig = oferta_preparar_fig(fig)
    fig.update_layout(height=320, separators=",.", showlegend=False, barmode="group", bargap=0.25, margin=dict(t=14, b=10, l=10, r=10))
    fig.update_xaxes(title=dict(text="Nombre de dormitoris", font=dict(size=12)), type="category", categoryorder="array", categoryarray=etiquetes)
    fig.update_yaxes(title=None, rangemode="tozero", tickformat=",.0f")
    return fig


@st.cache_data(show_spinner=False, max_entries=8)
def oferta_excel_historic(taules, nom_fitxer):
    """L'Excel de l'històric de Catalunya amb el mateix botó que la resta de l'app (⬇ Excel, a la dreta). Una taula per full:
    indicadors a les files i semestres a les columnes. `taules`: tupla de (nom del full, DataFrame, files amb un decimal)."""
    towrite = io.BytesIO()
    with pd.ExcelWriter(towrite, engine="openpyxl") as writer:
        for nom, df, un_decimal in taules:
            _escriu_full_excel(writer, df, nom, "#,##0", un_decimal)
    towrite.seek(0)
    b64 = base64.b64encode(towrite.read()).decode("latin-1")
    return (f'<div class="excel-pantalla-barra"><a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" '
            f'download="{nom_fitxer}"><button class="download-button excel-pantalla-boto" '
            f'title="Descarrega l\'Excel amb tots els semestres (un full per tipologia)">⬇ Excel</button></a></div>')


def oferta_taules_excel_historic(historic):
    noms_files = {"Unitats": "Habitatges", "Superfície mitjana (m² útils)": "Superfície útil mitjana (m²)",
                  "Preu de venda per m² útil (€)": "Preu mitjà (€/m² útil)", "Preu mitjà de venda de l'habitatge (€)": "Preu mitjà (€)"}
    taules = []
    for tipologia, nom_full in (("TOTAL HABITATGES", "Total"), ("HABITATGES PLURIFAMILIARS", "Plurifamiliars"), ("HABITATGES UNIFAMILIARS", "Unifamiliars")):
        if tipologia not in historic.columns.get_level_values(0):
            continue
        df = historic[tipologia][list(noms_files)].rename(columns=noms_files).T
        if tipologia == "TOTAL HABITATGES" and "PROMOCIONS" in historic.columns.get_level_values(0):
            df.loc["Promocions"] = historic[("PROMOCIONS", "Nombre de promocions")]
            df = df.loc[["Promocions", *noms_files.values()]]
        df.index.name = "Indicador"
        df.columns.name = None
        taules.append((nom_full, df, ("Superfície útil mitjana (m²)",)))
    return tuple(taules)


def oferta_preus_catalunya(dades, edicio, historic):
    oferta_targetes_catalunya(historic, edicio)

    st.subheader("Evolució semestral")
    st.markdown(oferta_excel_historic(oferta_taules_excel_historic(historic), f"Estudi_oferta_Catalunya_APCE_{OFERTA_EDICIONS[0]}_{OFERTA_EDICIONS[-1]}.xlsx"),
                unsafe_allow_html=True)
    oferta_llegenda([("var(--app-text)", "Total", "linia"), (COLOR_VERD, "Plurifamiliars", "linia"), (COLOR_DAURAT, "Unifamiliars", "linia")])
    _, preu_m2, preu, superficie = OFERTA_INDICADORS
    esq, dre = st.columns((1, 1))
    for espai, (_, variable, decimals, unitat, titol) in zip((esq, dre), (preu_m2, preu)):
        with espai:
            oferta_mostra(titol, oferta_fig_historic(historic, variable, decimals, unitat, edicio))
    col_a, col_b, col_c = st.columns((1, 1, 1))
    with col_a:
        oferta_mostra(superficie[4], oferta_fig_historic(historic, superficie[1], superficie[2], superficie[3], edicio))
    with col_b:
        oferta_mostra("Habitatges en oferta", oferta_fig_historic(historic, "Unitats", 0, "", edicio, apilat=True))
    with col_c:
        oferta_mostra("Promocions en oferta", oferta_fig_promocions(historic, edicio))

    st.subheader(f"Segons el nombre de dormitoris · {edicio}")
    oferta_llegenda([(COLOR_VERD, "Plurifamiliars", "barra"), (COLOR_DAURAT, "Unifamiliars", "barra"), ("var(--app-text)", "Total", "linia")])
    col_a, col_b, col_c = st.columns((1, 1, 1))
    for espai, (titol, columna, unitat, decimals) in zip(
            (col_a, col_b, col_c),
            (("Preu mitjà per m² útil (€/m²)", "Preu m2 útil", " €/m²", 0), ("Preu mitjà de l'habitatge (€)", "Preu mitjà", " €", 0),
             ("Superfície útil mitjana (m²)", "Superfície útil", " m²", 1))):
        with espai:
            oferta_mostra(titol, oferta_fig_per_dormitoris(dades, columna, unitat, decimals))


@st.cache_data(show_spinner=False)
def oferta_taula_comparativa(df_final, nivell, geo, periodes):
    df = df_final[(df_final["Nivell"] == nivell) & df_final["Període"].isin(periodes)]
    if geo is not None:
        df = df[df["GEO"] == geo]
    taula = df.pivot(index="Període", columns=["Tipologia", "Variable"], values="Valor")
    # Amb oferta total coneguda, la tipologia que no hi surt té zero habitatges (no és una dada que falti).
    for tipologia in {t for t, v in taula.columns if v == "Unitats" and t != "TOTAL HABITATGES"}:
        taula.loc[taula[("TOTAL HABITATGES", "Unitats")].notna() & taula[(tipologia, "Unitats")].isna(), (tipologia, "Unitats")] = 0
    return taula.sort_index(axis=1).reindex(periodes)


def oferta_filtra_geo(df, columna_geo, valor):
    if columna_geo is None:
        return df
    if columna_geo == "Nom DIST":
        return df[(df["Municipi"] == "Barcelona") & (df["Nom DIST"] == valor)]
    return df[df[columna_geo] == valor]


@st.cache_data(show_spinner=False)
def oferta_grafic_distribucio(df, kpi):
    if df.empty:
        return oferta_fig_no_disponible(kpi, "No hi ha dades per a la zona seleccionada.")
    fig = px.histogram(df, x=kpi, nbins=25)
    fig.update_traces(marker=dict(color=OFERTA_COLOR_BARRES))
    mitjana = oferta_mitjana(df[kpi])
    if pd.notna(mitjana):
        fig.add_vline(x=mitjana, line_dash="dash", line_width=2, line_color=COLOR_TOTAL, annotation_text=f"Mitjana: {oferta_format_num(mitjana, 0)}", annotation_position="top")
    fig.update_layout(xaxis_title=kpi, yaxis_title="Nombre d'habitatges")
    return oferta_preparar_fig(fig)


@st.cache_data(show_spinner=False)
def oferta_matriu_hab_lav(df, pivot_name):
    cols = ["Preu mitjà", "Preu m2 útil", "Superfície útil"]
    resum = df.groupby(["Total dormitoris", "Banys i lavabos"])[cols].mean().reset_index()
    resum = resum[(resum["Total dormitoris"] >= 0) & (resum["Banys i lavabos"] > 0)]
    resum["Total dormitoris"] = resum["Total dormitoris"].astype(int).map(lambda n: f"{n} habitació" if n == 1 else f"{n} habitacions")
    resum["Banys i lavabos"] = resum["Banys i lavabos"].astype(int).map(lambda n: f"{n} lavabo" if n == 1 else f"{n} lavabos")
    resum[cols] = resum[cols].map(oferta_format_catala)
    # Les combinacions que no existeixen a l'oferta (p. ex. 1 habitació amb 4
    # lavabos) sortien com a "NaN": aquestes matrius es pinten amb .to_html()
    # directe i no passen per format_dataframes(), que és qui posa el guió a la
    # resta de taules de l'app. El fillna va aquí i no als quatre punts de crida
    # perquè quedi cobert també si se n'afegeix cap més.
    return resum.pivot(index="Total dormitoris", columns="Banys i lavabos",
                       values=pivot_name).fillna("—")


# (variable de la font, títol de la targeta, decimals, unitat)
OFERTA_TARGETES = [
    ("Unitats", "Habitatges en oferta", 0, ""),
    ("Superfície mitjana (m² útils)", "Superfície útil mitjana", 1, " m²"),
    ("Preu de venda per m² útil (€)", "Preu de venda per m² útil", 0, " €"),
    ("Preu mitjà de venda de l'habitatge (€)", "Preu de venda mitjà", 0, " €"),
]
OFERTA_TIPOLOGIES_DETALL = (("HABITATGES PLURIFAMILIARS", "Plurifamiliars"), ("HABITATGES UNIFAMILIARS", "Unifamiliars"))


def oferta_targetes_evolucio(df_final, nivell, geo, periodes):
    """Variació interanual entre dos semestres equivalents."""
    anterior_edicio, edicio = periodes
    d = df_final[(df_final["Nivell"] == nivell) & df_final["Període"].isin(periodes)]
    if geo is not None:
        d = d[d["GEO"] == geo]

    def _valors(variable, tipologia):
        q = d[(d["Variable"] == variable) & (d["Tipologia"] == tipologia)]
        v = pd.to_numeric(q.set_index("Període")["Valor"], errors="coerce")
        valors = {a: float(v[a]) if a in v.index and pd.notna(v[a]) and v[a] > 0 else None for a in periodes}
        if variable == "Unitats" and tipologia != "TOTAL HABITATGES":   # amb oferta total, la tipologia absent són zero habitatges
            total = _valors(variable, "TOTAL HABITATGES")
            valors = {a: 0.0 if valors[a] is None and total[a] is not None else valors[a] for a in periodes}
        return valors

    def _text(v, decimals, unitat):
        return "—" if v is None else f"{oferta_format_num(v, decimals)}{unitat}"

    def _pastilla(valors):
        actual, anterior = valors.get(edicio), valors.get(anterior_edicio)
        if actual is None or not anterior:
            return ""
        v = round((actual / anterior - 1) * 100, 1)
        classe, fletxa = ("ot-puja", "▲") if v > 0 else (("ot-baixa", "▼") if v < 0 else ("ot-igual", "="))
        return f'<span class="ot-var {classe}">{fletxa} {oferta_format_num(abs(v), 1)} %</span>'

    presents = [(t, nom) for t, nom in OFERTA_TIPOLOGIES_DETALL if any(_valors("Unitats", t).values())]
    subtitol = f"<small>{presents[0][1]}</small>" if len(presents) == 1 else ""
    targetes = []
    for variable, titol, decimals, unitat in OFERTA_TARGETES:
        total = _valors(variable, "TOTAL HABITATGES")
        maxim = max([v for v in total.values() if v is not None], default=0)
        barres = "".join(
            f'<div class="ot-fila{" ot-actual" if a == edicio else ""}" style="grid-template-columns: 7ch minmax(0, 1fr) auto"><span>{a}</span>'
            f'<div><i style="width:{(total[a] / maxim * 100) if total[a] else 0:.1f}%"></i></div>'
            f'<b>{_text(total[a], decimals, unitat)}</b></div>'
            for a in periodes
        )
        detall = ""
        if len(presents) > 1:
            linies = ""
            for tipologia, nom in presents:
                v = _valors(variable, tipologia)
                linies += (f'<div class="ot-tipus"><span>{nom}</span><b>{_text(v[edicio], decimals, unitat)}</b>'
                           f'<span>{_pastilla(v)}</span></div>')
            detall = f'<div class="ot-detall">{linies}</div>'
        targetes.append(
            f'<div class="oferta-targeta"><div class="ot-titol">{titol}{subtitol}</div>'
            f'<div class="ot-principal"><span class="ot-valor">{_text(total[edicio], decimals, unitat)}</span>{_pastilla(total)}</div>'
            f'{barres}{detall}</div>'
        )
    return f'<div class="oferta-targetes">{"".join(targetes)}</div>'


def oferta_edicio_triada(clau):
    """Edició triada a la barra, llegida abans de pintar-la: les llistes de territoris i d'apartats en depenen."""
    edicio = st.session_state.get(f"_any_{clau}" if SELECTORS_AMB_BOTONS else clau)
    return edicio if edicio in OFERTA_EDICIONS else OFERTA_EDICIONS[-1]


def oferta_apartats_zona(edicio):
    """Apartats de la pàgina d'un municipi o d'un districte."""
    apartats = ["Preus i superfícies", *OFERTA_BLOCS]
    if len(oferta_comparables(edicio)) == 2:
        apartats.append("Comparativa 2025–2026")
    return apartats


def oferta_apartats(clau, opcions):
    """Apartats que s'han de pintar: el triat a la barra (només es calcula aquest). Amb GRAFICS_EN_PESTANYES = False, tots, un sota
    l'altre, i la barra no en porta el selector."""
    if not GRAFICS_EN_PESTANYES:
        return opcions
    return [tria_apartat(clau, opcions)]


def oferta_marca_apartat():
    """Marca on comença l'apartat triat (vegeu baixa_a_apartat)."""
    st.markdown('<div class="apartat-inici"></div>', unsafe_allow_html=True)


def oferta_detall_zona(df_geo, df_final, nivell, geo, edicio, triats):
    """Cos de la pàgina d'un municipi o d'un districte, repartit en els mateixos apartats que la de Catalunya."""
    oferta_marca_apartat()

    def _parella(esquerra, dreta):
        col_esq, col_dre = st.columns((1, 1))
        with col_esq:
            oferta_mostra(*esquerra)
        with col_dre:
            oferta_mostra(*dreta)

    def _taula_evolucio():
        taula = oferta_taula_comparativa(df_final, nivell, geo, oferta_comparables(edicio))
        st.markdown(taula_html_es(taula, precision=0), unsafe_allow_html=True)
        st.markdown(oferta_filedownload(taula, f"Estudi_oferta_APCE_{geo}.xlsx"), unsafe_allow_html=True)

    if "Preus i superfícies" in triats:
        _parella(("Distribució de Preus per m² útil", oferta_grafic_distribucio(df_geo, "Preu m2 útil")),
                 ("Distribució de Superfície útil", oferta_grafic_distribucio(df_geo, "Superfície útil")))
        taula_left, taula_right = st.columns((1, 1))
        with taula_left:
            st.markdown("**Preus per m² útil segons nombre d'habitacions i lavabos**")
            st.markdown(oferta_matriu_hab_lav(df_geo, "Preu m2 útil").to_html(), unsafe_allow_html=True)
        with taula_right:
            st.markdown("**Superfície en m² útils segons nombre d'habitacions i lavabos**")
            st.markdown(oferta_matriu_hab_lav(df_geo, "Superfície útil").to_html(), unsafe_allow_html=True)
        if len(oferta_comparables(edicio)) == 1:
            _taula_evolucio()
    columna = "Municipi" if nivell == "Municipis" else "Nom DIST"
    oferta_mostra_descripcio(oferta_dades_totals, columna, geo, edicio, triats)
    if "Comparativa 2025–2026" in triats:
        periodes = oferta_comparables(edicio)
        st.subheader(f"{geo} · {periodes[0]} i {periodes[1]}")
        _taula_evolucio()
        st.markdown(oferta_targetes_evolucio(df_final, nivell, geo, periodes), unsafe_allow_html=True)


def oferta_etiqueta_metrica_mapa(variable, unitats):
    if variable == "Unitats":
        return "Habitatges en oferta"
    if pd.isna(unitats) or str(unitats).strip() == "":
        return "Valor"
    return str(unitats)


@st.cache_data(show_spinner=False)
def oferta_prep_map_df(df_final, edicio, tipologia, variable):
    df = df_final[(df_final["Període"] == edicio) & (df_final["Tipologia"] == tipologia) & (df_final["Variable"] == variable) & (df_final["Nivell"] == "Municipis")][["codiine", "GEO", "Valor", "Unitats"]].copy()
    df.columns = ["municipi", "nom_muni", "valor", "unitats"]
    df = df.dropna(subset=["municipi"])
    df["municipi"] = df["municipi"].astype(int)
    df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
    df["valor_txt"] = df["valor"].map(lambda x: oferta_format_catala(x) if pd.notna(x) else "")
    df["metrica"] = df.apply(lambda r: oferta_etiqueta_metrica_mapa(variable, r["unitats"]), axis=1)
    return df


@st.cache_data(show_spinner=False, max_entries=64)
def oferta_html_mapa_municipis(_shp, df_map, title, dark_mode):
    """El mapa de municipis de l'Estudi d'Oferta ja renderitzat (vegeu mostra_mapa_folium),
    un sol cop per combinació d'indicador, període i tipologia (df_map) i tema, i compartit
    entre sessions."""
    return oferta_folium_map(oferta_capa_mapa_municipis(_shp, df_map), title, dark_mode).get_root().render()


def oferta_capa_mapa_municipis(_shp, df_map):
    """Capa del mapa de municipis de l'Estudi d'Oferta: GeoJSON reduït a les columnes que es
    mostren (vegeu _geojson_mapa) i el color de cada municipi ja resolt. Abans el color es
    calculava a cada clic, municipi a municipi, dins del style_function de folium. No es
    cacheja per separat: només la fa servir oferta_html_mapa_municipis."""
    shp = _shp.copy()
    if "nom_muni" in shp.columns:
        shp = shp.rename(columns={"nom_muni": "nom_muni_shp"})
    tmp = shp.merge(df_map, on="municipi", how="left")
    if "nom_muni_shp" in tmp.columns:
        tmp["nom_muni"] = tmp["nom_muni"].fillna(tmp["nom_muni_shp"])
    tmp["valor_txt"] = tmp.get("valor_txt", pd.Series(index=tmp.index, dtype="string")).fillna("")
    tmp["metrica"] = tmp.get("metrica", pd.Series(index=tmp.index, dtype="string")).fillna("")
    vals = tmp["valor"].dropna()
    minim = float(vals.min()) if not vals.empty else 0.0
    maxim = float(vals.max()) if not vals.empty else 0.0
    tmp["color"] = tmp["valor"].map(lambda v: oferta_color_mapa(v, minim, maxim))
    tmp["opacitat"] = np.where(tmp["valor"].notna(), 0.78, 0.35)
    return _geojson_mapa(tmp, ["nom_muni", "valor_txt", "metrica", "color", "opacitat"])


# Es crea un sol cop: abans es tornava a construir per a cadascun dels 947 municipis.
OFERTA_PALETA_MAPA = colors.LinearSegmentedColormap.from_list("oferta_paleta_mapa", [OFERTA_COLOR_CLAR, OFERTA_COLOR_FOSC])


def oferta_color_mapa(valor, minim, maxim):
    if valor is None or pd.isna(valor):
        return OFERTA_COLOR_SURFACE
    if maxim == minim:
        return OFERTA_COLOR_BARRES
    ratio = (float(valor) - minim) / (maxim - minim)
    return colors.to_hex(OFERTA_PALETA_MAPA(ratio))


def oferta_folium_map(capa, title, dark_mode):
    tiles = TILES_FOSC if dark_mode else TILES_CLAR
    # Sense width/height: el mapa omple l'iframe de mostra_mapa_folium (MAPA_ALCADA).
    m = folium.Map([41.7, 1.6], zoom_start=8, tiles=None)
    folium.TileLayer(tiles, attr=TILES_ATRIBUCIO, max_native_zoom=TILES_ZOOM_NATIU_MAX).add_to(m)
    folium.GeoJson(
        capa,
        name=title,
        tooltip=folium.GeoJsonTooltip(fields=["nom_muni", "valor_txt", "metrica"], aliases=["Municipi:", "Valor:", "Mètrica:"], localize=True, sticky=True),
        style_function=lambda feature: {
            "fillColor": feature["properties"]["color"],
            "color": OFERTA_COLOR_MUTED,
            "weight": 0.35,
            "fillOpacity": feature["properties"]["opacitat"],
        },
        highlight_function=lambda feature: {"weight": 1.4, "color": OFERTA_COLOR_FOSC, "fillOpacity": 0.9},
    ).add_to(m)
    folium.LayerControl().add_to(m)
    return m


@st.cache_data(show_spinner=False)
def oferta_preparar_punts_habitatges(dades_totals, edicio, tipologia):
    cols = ["latitude", "longitude", "Municipi", "Preu mitjà", "Preu m2 útil", "Superfície útil", "Total dormitoris", "Banys i lavabos"]
    df = dades_totals[
        (dades_totals["Període"] == edicio)
        & (dades_totals["TIPOG"] == tipologia)
        & dades_totals["latitude"].notna()
        & dades_totals["longitude"].notna()
    ][cols].copy()
    return df.to_dict("records")


# Distància màxima (m) perquè dos habitatges comparteixin punt al mapa d'habitatges en oferta.
OFERTA_DISTANCIA_AGRUPACIO_M = 15


def _distancia_m(lat1, lon1, lat2, lon2):
    """Distància real en metres entre dos punts (fórmula del haversinus)."""
    f1, f2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((f2 - f1) / 2) ** 2 + math.cos(f1) * math.cos(f2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(a))


def oferta_agrupar_punts_habitatges(punts):
    """Agrupa en un únic punt de mapa els habitatges del mateix edifici o d'edificis
    contigus: primer els que comparteixen coordenades (arrodonides a 5 decimals, ~1 m) i
    després les ubicacions a OFERTA_DISTANCIA_AGRUPACIO_M metres o menys. Abans només
    s'agrupaven les coordenades idèntiques, i les ubicacions a pocs metres (sovint el mateix
    edifici anunciat per dues immobiliàries: 116 ubicacions a menys de 15 m el 2026 en
    plurifamiliar) quedaven en un clúster amb un número que no es desfeia ni al zoom màxim.
    Cada grup porta la llista completa d'habitatges per construir-ne un popup agregat.

    Agrupació per líder: les ubicacions es recorren de més a menys habitatges i cadascuna
    s'afegeix al grup més proper a la distància màxima o menys, o n'obre un de nou. El punt
    del grup és la ubicació que l'ha obert, de manera que dos punts del mapa mai no queden a
    menys d'aquesta distància i cap habitatge no queda més lluny del seu punt (sense
    l'encadenament de punt en punt, que podria ajuntar tot un carrer)."""
    ubicacions = {}
    for p in punts:
        ubicacions.setdefault((round(p["latitude"], 5), round(p["longitude"], 5)), []).append(p)
    # Ordre determinista: primer les ubicacions amb més habitatges, que seran el punt del grup.
    ordre = sorted(ubicacions.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    # Quadrícula aproximada en metres per comparar només amb els grups de les cel·les
    # veïnes. Les cel·les fan el doble de la distància màxima perquè l'aproximació (metres
    # per grau de longitud a 41,7°) no deixi cap veí fora; la comprovació final és la real.
    dist_max = OFERTA_DISTANCIA_AGRUPACIO_M
    cella = 2 * dist_max
    m_lat = 111_320.0
    m_lon = m_lat * math.cos(math.radians(41.7))
    grups, quadricula = [], {}
    for (lat, lon), units in ordre:
        cx, cy = int(lon * m_lon // cella), int(lat * m_lat // cella)
        millor, dist_millor = None, dist_max
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for g in quadricula.get((cx + dx, cy + dy), ()):
                    dist = _distancia_m(lat, lon, g["latitude"], g["longitude"])
                    if dist <= dist_millor:
                        millor, dist_millor = g, dist
        if millor is None:
            millor = {"latitude": lat, "longitude": lon, "units": []}
            grups.append(millor)
            quadricula.setdefault((cx, cy), []).append(millor)
        millor["units"].extend(units)
    resultat = []
    for g in grups:
        units = g["units"]
        preus = [u["Preu m2 útil"] for u in units if pd.notna(u.get("Preu m2 útil"))]
        resultat.append({
            "latitude": g["latitude"], "longitude": g["longitude"],
            "Municipi": units[0].get("Municipi", ""),
            "n": len(units),
            "preu_min": min(preus) if preus else None,
            "preu_max": max(preus) if preus else None,
            "units": units,
        })
    return resultat


def oferta_popup_grup_habitatges(grup):
    """Popup d'un punt del mapa: si només hi ha 1 habitatge, la fitxa d'abans; si n'hi
    ha més d'un (edifici/promoció amb diverses unitats al mateix punt, vegeu
    oferta_agrupar_punts_habitatges), una
    taula amb totes (amb scroll intern si n'hi ha moltes) en comptes d'intentar
    separar-les visualment al mapa."""
    n = grup["n"]
    titol = f"{n} habitatges" if n > 1 else "1 habitatge"
    if n == 1:
        u = grup["units"][0]
        return f"""
        <div style='font-family: Arial, sans-serif; min-width: 190px;'>
          <b>{grup['Municipi']}</b><br>
          Preu mitjà: {oferta_format_num(u.get('Preu mitjà'), 0)} €<br>
          Preu m² útil: {oferta_format_num(u.get('Preu m2 útil'), 0)} €/m²<br>
          Superfície útil: {oferta_format_num(u.get('Superfície útil'), 1)} m²
        </div>
        """
    files = "".join(
        f"<tr><td>{oferta_format_num(u.get('Total dormitoris'), 0)}</td>"
        f"<td>{oferta_format_num(u.get('Banys i lavabos'), 0)}</td>"
        f"<td>{oferta_format_num(u.get('Superfície útil'), 0)} m²</td>"
        f"<td>{oferta_format_num(u.get('Preu mitjà'), 0)} €</td>"
        f"<td>{oferta_format_num(u.get('Preu m2 útil'), 0)} €/m²</td></tr>"
        for u in grup["units"]
    )
    return f"""
    <div style='font-family: Arial, sans-serif; min-width: 280px; max-width: 340px;'>
      <b>{grup['Municipi']} — {titol} en aquest punt</b>
      <div style='max-height: 220px; overflow-y: auto; margin-top: 6px;'>
        <table style='width:100%; border-collapse: collapse; font-size: 12px;'>
          <thead>
            <tr style='text-align:left; border-bottom: 1px solid #999;'>
              <th>Hab.</th><th>Banys</th><th>Superf.</th><th>Preu</th><th>€/m²</th>
            </tr>
          </thead>
          <tbody>{files}</tbody>
        </table>
      </div>
    </div>
    """


@st.cache_data(show_spinner=False, max_entries=16)
def oferta_html_mapa_punts(_punts, edicio, tipologia, dark_mode, signatura):
    """Un mapa per edició, tipologia, tema i versió del JSON d'habitatges."""
    return oferta_mapa_punts_habitatges(_punts, dark_mode).get_root().render()


def oferta_mapa_punts_habitatges(punts, dark_mode):
    tiles = TILES_FOSC if dark_mode else TILES_CLAR
    # Sense width/height: el mapa omple l'iframe de mostra_mapa_folium (MAPA_ALCADA).
    m = folium.Map([41.7, 1.6], zoom_start=8, tiles=None)
    folium.TileLayer(tiles, attr=TILES_ATRIBUCIO, max_native_zoom=TILES_ZOOM_NATIU_MAX).add_to(m)
    dades_fast = []
    for grup in oferta_agrupar_punts_habitatges(punts):
        if grup["n"] > 1:
            rang = (
                f"{oferta_format_num(grup['preu_min'], 0)}–{oferta_format_num(grup['preu_max'], 0)} €/m²"
                if grup["preu_min"] is not None else ""
            )
            tooltip = f"{grup['Municipi']} · {grup['n']} habitatges · {rang}"
        else:
            u = grup["units"][0]
            tooltip = f"{grup['Municipi']} · {oferta_format_num(u.get('Preu m2 útil'), 0)} €/m²"
        dades_fast.append([grup["latitude"], grup["longitude"], oferta_popup_grup_habitatges(grup).replace("\n", " "), tooltip])
    callback = """
    function (row) {
        var marker = L.marker(new L.LatLng(row[0], row[1]));
        marker.bindPopup(row[2], {maxWidth: 360});
        marker.bindTooltip(row[3]);
        return marker;
    }
    """
    # A partir del zoom 17 cada punt es veu amb el seu marcador, sense números: amb
    # l'agrupació a 15 m ja no queden punts prou a prop per tapar-se del tot.
    FastMarkerCluster(dades_fast, callback=callback, name="Habitatges en oferta", options={"disableClusteringAtZoom": 17}).add_to(m)
    return m


# st.fragment: canviar el tipus de mapa, l'indicador, el període o la tipologia només torna a
# executar aquesta funció, i no l'script sencer. Llegeix oferta_df_final i
# oferta_dades_totals, que la secció "Estudi d'Oferta Obra Nova" calcula abans de cridar-la.
@st.fragment
def oferta_seccio_mapa_interactiu():
    opc = {
        "Habitatges en oferta": "Unitats",
        "Superfície mitjana": "Superfície mitjana (m² útils)",
        "Preu mitjà": "Preu mitjà de venda de l'habitatge (€)",
        "Preu m² útil": "Preu de venda per m² útil (€)",
    }
    dark_mode = st.session_state.get("theme") == "dark"
    fila_n1 = st.container()
    with fila_n1:
        st.markdown('<div class="sel-fila-anchor"></div>', unsafe_allow_html=True)
        tipus_mapa = st.radio("Tipus de mapa", ["Mapa de municipis", "Mapa d'habitatges en oferta"], horizontal=True, label_visibility="collapsed", key="oferta_tipus_mapa")
        panell = st.container()

    with panell:
        st.markdown('<div class="sel-fila-anchor filtres-anchor"></div>', unsafe_allow_html=True)
        if tipus_mapa == "Mapa de municipis":
            label = st.selectbox("Indicador", list(opc.keys()), key="oferta_mapa_indicador", label_visibility="collapsed")
            tipologia = st.selectbox("Tipologia", sorted(oferta_df_final["Tipologia"].dropna().str.lower().str.capitalize().unique().tolist()), key="oferta_mapa_tipologia", label_visibility="collapsed")
        else:
            tipologies_punts = sorted(oferta_dades_totals["TIPOG"].dropna().unique().tolist())
            tipologia_punts = st.selectbox("Tipologia", tipologies_punts, key="oferta_tipologia_punts", label_visibility="collapsed")
        edicio = st.radio("Període", OFERTA_EDICIONS, index=len(OFERTA_EDICIONS)-1, horizontal=True,
                          key="oferta_mapa_periode", label_visibility="collapsed")

    if tipus_mapa == "Mapa de municipis":

        tipologia_upper = tipologia.upper()
        variable_mapa = opc[label]
        df_map = oferta_prep_map_df(oferta_df_final, edicio, tipologia_upper, variable_mapa)

        oferta_titol_seccio("Mapa de municipis")
        mostra_mapa_folium(oferta_html_mapa_municipis(shapefile_mun, df_map, f"{label} · {tipologia.lower().capitalize()} · {edicio}", dark_mode))
    else:
        oferta_titol_seccio("Mapa d'habitatges en oferta")
        punts = oferta_preparar_punts_habitatges(oferta_dades_totals, edicio, tipologia_punts)
        if punts:
            mostra_mapa_folium(oferta_html_mapa_punts(punts, edicio, tipologia_punts, dark_mode, oferta_signatura))
        else:
            st.info("No hi ha coordenades disponibles.")


# ========== PLANTILLA DELS PRIMERS SEMESTRES ==========
# L'estructura de l'apartat quan l'edició publicada és un primer semestre (OFERTA_ES_1S): la que es va publicar amb l'informe del juliol del
# 2026 (commit 662e446). Els gràfics que en depenen porten el prefix oferta1s_; la resta (dades, taules, targetes, mapes) és comuna.
# Dues diferències volgudes: no hi ha el gràfic d'aparcament (dada no fiable al juliol del 2026) i els gràfics on la majoria dels
# habitatges no té la dada no surten (vegeu oferta1s_consta).
OFERTA1S_MAX_NO_CONSTA = 0.5

# Paràgrafs de l'informe, per edició. Si n'hi ha, surten només amb aquella edició triada.
OFERTA1S_TEXTOS_INFORME = {"2026": {
    "introduccio": """L'anàlisi s'estructura en nivells territorials de detall creixent: resultats agregats per al conjunt de Catalunya, desglossament per províncies, per àmbits territorials, per corones metropolitanes de Barcelona —analitzant de manera diferenciada el municipi de Barcelona, la primera i la segona corona—, i finalment a escala municipal i de districte de la ciutat de Barcelona, identificant els mercats locals amb major oferta i els nivells de preu de cada territori.""",
    "tipologies": """L'oferta continua dominada per l'habitatge plurifamiliar i concentrada en les tipologies de 2 i 3 dormitoris, mentre el producte compacte registra els preus unitaris més elevats.""",
    "territori": """El diferencial de preus entre els àmbits territorials es redueix, tot i que continua sent important: davant la pressió del litoral i l'entorn metropolità, el Camp de Tarragona es manté estable i els àmbits d'interior — Ponent, Comarques Centrals i Terres de l'Ebre— conserven preus a l'entorn o per sota dels 3.600 €/m² i mercats d'obra nova encara amb volums relativament limitats, amb l'Alt Pirineu i Aran com a excepció singular lligada a la segona residència de muntanya amb un producte més orientat al segment premium.""",
    "provincies": """El mapa provincial confirma la forta heterogeneïtat territorial del mercat d'obra nova a Catalunya. Barcelona (5.513 €/m²) i Girona (5.397 €/m²) es consoliden com les províncies de preus més alts en nivells per damunt de la mitjana catalana (5.186 €/m²), mentre que Tarragona (3.893 €/m²) i Lleida (3.234 €/m²) mantenen xifres sensiblement inferiors. L'evolució interanual accentua aquesta bretxa: Girona registra el major creixement (+14,8% en preu/m²), seguida de Barcelona (+8,4%) i Tarragona (+7,6%), amb Lleida pràcticament estable (+0,3%). Barcelona concentra, a més, dues de cada tres promocions actives a Catalunya, la qual cosa evidencia que la pressió de demanda i l'escassetat de producte continuen focalitzades a l'eix metropolità i el litoral nord.""",
    "ambits": """L'anàlisi per àmbits territorials revela dos pols de preu diferenciats. Al capdavant se situa el Metropolità (5.631 €/m²), que concentra el gruix de l'activitat promotora. El segueixen les Comarques Gironines (5.345 €/m²) i el Penedès (5.149 €/m²), que es beneficien de la seva condició de territoris d'expansió natural de l'àrea metropolitana i del litoral nord, i, de manera destacada, l'Alt Pirineu i Aran (5.079 €/m²), on el producte de muntanya orientat a segona residència assoleix preus unitaris comparables als metropolitans malgrat la seva reduïda dimensió de mercat. En un segon esglaó se situen el Camp de Tarragona (3.932 €/m²) i les Comarques Centrals (3.564 €/m²), mentre que Ponent (2.831 €/m²) i les Terres de l'Ebre (3.074 €/m²) tanquen la classificació amb els preus més assequibles de Catalunya.""",
    "districtes_barcelona": """L'anàlisi per districtes revela una Barcelona a dues velocitats, amb un diferencial important entre extrems. L'Eixample (17.594 €/m²) i Sant Martí (12.317 €/m²), únics districtes per damunt de la mitjana municipal, concentren una oferta escassa i de perfil luxe dirigida a un comprador patrimonialista i internacional, la qual cosa dispara la mitjana d'ambdós districtes. Per sota de la mitjana de la ciutat s'ordenen Horta-Guinardó (8.596 €/m²), Gràcia (7.577 €/m²), Sant Andreu (7.390 €/m²), Ciutat Vella (6.664 €/m²) i Sants-Montjuïc (6.335 €/m²), si bé algunes d'aquestes xifres vénen definides pel poc producte puntualment en oferta durant el primer semestre de l'any.""",
}}

OFERTA1S_VARIABLES_QUALITATS = ["Aire condicionat", "Bomba de calor", "Calefacció", "Armaris encastats"]
OFERTA1S_VARIABLES_EQUIPAMENTS = ["Zona enjardinada", "Piscina comunitària", "Traster", "Ascensor", "Equipament Esportiu"]
OFERTA1S_VARIABLES_CARACTERISTIQUES = ["Total dormitoris", "Banys i lavabos", "Terrasses, balcons i patis"]


def oferta1s_mostra_text_informe(clau, edicio):
    text = OFERTA1S_TEXTOS_INFORME.get(edicio, {}).get(clau)
    if text:
        st.markdown(f'<div class="oferta-text-informe">{text}</div>', unsafe_allow_html=True)


def oferta1s_categoritzar_banys(valor):
    if pd.isna(valor):
        return pd.NA
    valor = int(valor)
    return f"{valor} Bany" if valor <= 1 else "2 i més Banys"


def oferta1s_adaptar_dades(df):
    """Les columnes dels gràfics d'aquesta plantilla. El balcó i el certificat en tràmit només consten al text de l'anunci."""
    anunci = df["characteristics"].astype("string").str.lower().fillna("")
    df["Banys i lavabos_cat"] = df["bathrooms"].apply(oferta1s_categoritzar_banys)
    df["QENERGC"] = df["QENERGC"].mask(df["QENERGC"].eq("No consta") & anunci.str.contains("en trámite", regex=False), "En tràmit").replace({"No consta": "Sense informació"})
    for nom, camp in {"Zona enjardinada": "garden", "Piscina comunitària": "swimming_pool", "Traster": "storage", "Ascensor": "lift",
                      "Equipament Esportiu": "sports", "Aire condicionat": "air_conditioning",
                      "Armaris encastats": "fitted_wardrobes"}.items():
        df[nom] = df[camp]
    df["Terrasses, balcons i patis"] = (df["terrace"].eq(1) | df["balcon"].eq(1) | anunci.str.contains("balcón", regex=False)).astype(int)
    df["Calefacció"] = ((df["heating_individual"] == 1) | (df["heating_central"] == 1)).astype(int)
    ht = df["heating_type"].str.lower().fillna("")
    df["De gasoil"] = ht.str.contains("gasoil|gasóleo|gasoleo").astype(int)
    df["De propà"] = ht.str.contains("propan|propà|butan").astype(int)
    df["De gas natural"] = (ht.str.contains("natural") | ht.eq("gas")).astype(int)
    df["D'electricitat"] = ht.str.contains("el[eé]ctr|bomba").astype(int)
    df["Bomba de calor"] = ht.str.contains("bomba").astype(int)
    df["No s'indica tipus"] = (df[["De gasoil", "De propà", "De gas natural", "D'electricitat"]].sum(axis=1) == 0).astype(int)
    return df.drop(columns="characteristics")


def oferta1s_consta(no_consta):
    """Si un gràfic té prou dades: com a màxim la meitat dels habitatges de la zona sense la dada."""
    return bool(no_consta.mean() <= OFERTA1S_MAX_NO_CONSTA)


@st.cache_data(show_spinner=False)
def oferta1s_grafic_principals_tipologies(df_hab):
    if df_hab.empty:
        return oferta_fig_no_disponible("Característiques", "No hi ha dades per al filtre seleccionat.")
    taula = df_hab.groupby(["Total dormitoris", "Banys i lavabos"]).size().div(len(df_hab)).reset_index(name="Proporcions").sort_values(by="Proporcions", ascending=False)
    taula["Proporcions"] = taula["Proporcions"] * 100
    taula["Tipologia"] = np.where(
        taula["Banys i lavabos"].fillna(0).astype(int) == 1,
        taula["Total dormitoris"].fillna(0).astype(int).astype(str) + " dormitoris i " + taula["Banys i lavabos"].fillna(0).astype(int).astype(str) + " bany",
        taula["Total dormitoris"].fillna(0).astype(int).astype(str) + " dormitoris i " + taula["Banys i lavabos"].fillna(0).astype(int).astype(str) + " banys",
    )
    fig = px.bar(taula.head(4), x="Proporcions", y="Tipologia", orientation="h", title="Principals tipologies dels habitatges en oferta (%)")
    fig.update_traces(marker=dict(color=OFERTA_COLOR_BARRES))
    return oferta_preparar_fig(fig)


@st.cache_data(show_spinner=False)
def oferta1s_grafic_qualitats_equipaments(df_hab):
    if df_hab.empty:
        return oferta_fig_no_disponible("Qualitats i equipaments", "No hi ha dades.")
    files = []
    for grup, variables in [("Qualitats", OFERTA1S_VARIABLES_QUALITATS), ("Equipaments", OFERTA1S_VARIABLES_EQUIPAMENTS)]:
        for variable in variables:
            if variable in df_hab.columns:
                percentatge = pd.to_numeric(df_hab[variable], errors="coerce").sum() * 100 / len(df_hab)
                if percentatge > 0:
                    files.append({"Variable": variable, "Grup": grup, "Percentatge": percentatge})
    taula = pd.DataFrame(files)
    if taula.empty:
        return oferta_fig_no_disponible("Qualitats i equipaments", "No hi ha variables disponibles amb valor.")
    taula = taula.sort_values("Percentatge", ascending=True)
    fig = px.bar(taula, x="Percentatge", y="Variable", color="Grup", orientation="h",
                 color_discrete_map={"Qualitats": OFERTA_COLOR_BARRES, "Equipaments": OFERTA_COLOR_ACCENT},
                 labels={"Percentatge": "Habitatges amb aquesta característica (%)", "Variable": ""})
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return oferta_preparar_fig(fig)


@st.cache_data(show_spinner=False)
def oferta1s_grafic_mitjanes(df_hab, columna, etiqueta):
    if df_hab.empty:
        return oferta_fig_no_disponible(etiqueta, "No hi ha dades.")
    metriques = ["Superfície útil", "Preu mitjà", "Preu m2 útil"]
    per_tipus = df_hab.groupby(["TIPOG", "Total dormitoris_cat"])[metriques].mean(numeric_only=True).reset_index()
    total = df_hab.groupby("Total dormitoris_cat")[metriques].mean(numeric_only=True).reset_index()
    total["TIPOG"] = "Total habitatges"
    taula = pd.concat([per_tipus, total], axis=0).rename(columns={"TIPOG": "Tipologia"})
    tipus = list(taula["Tipologia"].unique())
    fig = px.bar(taula, x=columna, y="Total dormitoris_cat", color="Tipologia", orientation="h",
                 color_discrete_map=dict(zip(tipus, colors_series(tipus))), barmode="group",
                 labels={columna: etiqueta, "Total dormitoris_cat": "Tipologia d'habitatge"})
    fig.update_layout(font=dict(size=13), legend=dict(orientation="h", yanchor="bottom", y=1, xanchor="right", x=0.75))
    return oferta_preparar_fig(fig)


@st.cache_data(show_spinner=False)
def oferta1s_grafic_tipologia_donut(df):
    if df.empty:
        return oferta_fig_no_disponible("Tipologia", "No hi ha dades.")
    data = df["TIPOG"].value_counts().reset_index()
    data.columns = ["Tipologia", "Habitatges"]
    fig = px.pie(data, values="Habitatges", names="Tipologia", hole=0.5)
    fig.update_traces(textposition="outside", textinfo="percent+label", marker=dict(colors=colors_series(data["Tipologia"])))
    return oferta_preparar_fig(fig)


@st.cache_data(show_spinner=False)
def oferta1s_grafic_dormitoris(df):
    recompte = df["Total dormitoris_cat"].value_counts().reset_index()
    recompte.columns = ["Dormitoris", "Habitatges"]
    fig = px.bar(recompte.sort_values("Dormitoris"), x="Dormitoris", y="Habitatges")
    fig.update_traces(marker=dict(color=OFERTA_COLOR_BARRES))
    return oferta_preparar_fig(fig)


@st.cache_data(show_spinner=False)
def oferta1s_grafic_lavabos(df):
    recompte = df["Banys i lavabos_cat"].value_counts().reset_index()
    recompte.columns = ["Banys i lavabos", "Habitatges"]
    fig = px.bar(recompte.sort_values("Banys i lavabos"), x="Banys i lavabos", y="Habitatges")
    fig.update_traces(marker=dict(color=OFERTA_COLOR_BARRES))
    return oferta_preparar_fig(fig)


@st.cache_data(show_spinner=False)
def oferta1s_grafic_tipologia_pie(df):
    recompte = df["TIPOG"].value_counts(normalize=True).mul(100).reset_index()
    recompte.columns = ["Tipologia", "Proporció"]
    fig = px.pie(recompte, values="Proporció", names="Tipologia", hole=0.4)
    fig.update_traces(textposition="outside", textinfo="percent+label", marker=dict(colors=colors_series(recompte["Tipologia"])))
    return oferta_preparar_fig(fig)


@st.cache_data(show_spinner=False)
def oferta1s_grafic_caracteristiques(df):
    if df.empty:
        return oferta_fig_no_disponible("Característiques", "No hi ha dades.")
    vals = df[OFERTA1S_VARIABLES_CARACTERISTIQUES].mean(numeric_only=True).reset_index()
    vals.columns = ["Característica", "Total"]
    vals = vals[vals["Total"] > 0]  # amaga les característiques sense cap habitatge (files buides al gràfic)
    fig = px.bar(vals.sort_values("Total"), x="Total", y="Característica", orientation="h")
    fig.update_traces(marker=dict(color=OFERTA_COLOR_BARRES))
    return oferta_preparar_fig(fig)


@st.cache_data(show_spinner=False)
def oferta1s_grafic_energetica(df):
    if df.empty:
        return oferta_fig_no_disponible("Qualificació energètica", "No hi ha dades.")
    taula = df["QENERGC"].value_counts().reset_index()
    taula.columns = ["Grup", "Habitatges"]
    # Les lletres tenen ordre (A → G): un sol to, de clar a fosc.
    color_energia = dict(zip("ABCDEFG", RAMPA_TERRACOTA + ["#4A1E0A"]))
    color_energia.update({"En tràmit": COLOR_BLAU, "Sense informació": COLOR_CONTEXT})
    fig = px.pie(taula, values="Habitatges", names="Grup", hole=0.4)
    fig.update_traces(textposition="outside", textinfo="percent+label", marker=dict(colors=[color_energia.get(g, COLOR_CONTEXT) for g in taula["Grup"]]))
    fig = oferta_preparar_fig(fig)
    fig.update_layout(margin=dict(l=80, r=80))  # marge extra perquè les etiquetes "outside" no es tallin
    return fig


@st.cache_data(show_spinner=False)
def oferta1s_grafic_calefaccio(df):
    cols = ["De gasoil", "De gas natural", "De propà", "D'electricitat", "No s'indica tipus"]
    taula = df[cols].sum().reset_index()
    taula.columns = ["Tipus", "Total"]
    taula = taula[taula["Total"] > 0]  # amaga els tipus al 0%: si no, les etiquetes "outside" se solapen entre elles
    fig = px.pie(taula, values="Total", names="Tipus", hole=0.4)
    fig.update_traces(textposition="outside", textinfo="percent+label", sort=False,
                      marker=dict(colors=[COLOR_CONTEXT if t == "No s'indica tipus" else c for t, c in zip(taula["Tipus"], colors_series(taula["Tipus"]))]))
    fig = oferta_preparar_fig(fig)
    fig.update_layout(margin=dict(l=80, r=80))
    return fig


def oferta1s_taula_comparativa(nivell, geo, periodes):
    taula = oferta_taula_comparativa(oferta_df_final, nivell, geo, periodes).dropna(how="all")
    taula.index.name = "Any"
    return taula


def oferta1s_apartat_comparativa():
    return f"Comparativa {OFERTA_EDICIONS[0]}–{OFERTA_EDICIONS[-1]}"


def oferta1s_apartats_zona(edicio):
    """Apartats de Catalunya (després de la introducció), d'un municipi o d'un districte. Amb la primera edició no hi ha comparativa."""
    apartats = ["Preus i superfícies", "Característiques", "Qualitats i equipaments"]
    return apartats if edicio == OFERTA_EDICIONS[0] else apartats + [oferta1s_apartat_comparativa()]


def oferta1s_graella(grafics):
    """Gràfics (títol, figura) de dos en dos; l'últim, si queda sol, a tota l'amplada."""
    for i in range(0, len(grafics), 2):
        fila = grafics[i:i + 2]
        for espai, (titol, figura) in zip(st.columns(len(fila)), fila):
            with espai:
                oferta_mostra(titol, figura)


def oferta1s_detall_zona(df_geo, nivell, geo, edicio, triats):
    """Cos de la pàgina d'un municipi o d'un districte."""
    oferta_marca_apartat()

    def _taula_evolucio():
        taula = oferta1s_taula_comparativa(nivell, geo, oferta_comparables(edicio))
        st.markdown(taula_html_es(taula, precision=0), unsafe_allow_html=True)
        st.markdown(oferta_filedownload(taula, f"Estudi_oferta_APCE_{geo}.xlsx"), unsafe_allow_html=True)

    if "Preus i superfícies" in triats:
        oferta1s_graella([("Distribució de Preus per m² útil", oferta_grafic_distribucio(df_geo, "Preu m2 útil")),
                          ("Distribució de Superfície útil", oferta_grafic_distribucio(df_geo, "Superfície útil"))])
        taula_left, taula_right = st.columns((1, 1))
        with taula_left:
            st.markdown("**Preus per m² útil segons nombre d'habitacions i lavabos**")
            st.markdown(oferta_matriu_hab_lav(df_geo, "Preu m2 útil").to_html(), unsafe_allow_html=True)
        with taula_right:
            st.markdown("**Superfície en m² útils segons nombre d'habitacions i lavabos**")
            st.markdown(oferta_matriu_hab_lav(df_geo, "Superfície útil").to_html(), unsafe_allow_html=True)
        if edicio == OFERTA_EDICIONS[0]:   # la taula resum, que amb l'altra edició és a la comparativa
            _taula_evolucio()
    if "Característiques" in triats:
        oferta1s_graella([("Habitatges a la venda segons nombre d'habitacions", oferta1s_grafic_dormitoris(df_geo)),
                          ("Habitatges a la venda segons nombre de lavabos", oferta1s_grafic_lavabos(df_geo)),
                          ("Característiques principals dels habitatges en oferta", oferta1s_grafic_caracteristiques(df_geo)),
                          ("Proporció d'habitatges en oferta a les promocions segons tipologia (%)", oferta1s_grafic_tipologia_pie(df_geo))])
    if "Qualitats i equipaments" in triats:
        grafics = [("Qualitats i equipaments dels habitatges en oferta", oferta1s_grafic_qualitats_equipaments(df_geo))]
        if oferta1s_consta(df_geo["QENERGC"].eq("Sense informació")):
            grafics.append(("Qualificació energètica dels habitatges en oferta (% d'habitatges)", oferta1s_grafic_energetica(df_geo)))
        if oferta1s_consta(df_geo["No s'indica tipus"]):
            grafics.append(("Proporció d'habitatges segons el tipus d'instal·lació de calefacció (%)", oferta1s_grafic_calefaccio(df_geo)))
        oferta1s_graella(grafics)
    if oferta1s_apartat_comparativa() in triats:
        st.subheader(f"Evolució {OFERTA_EDICIONS[0]}–{OFERTA_EDICIONS[-1]} · {geo}")
        _taula_evolucio()
        st.markdown(oferta_targetes_evolucio(oferta_df_final, nivell, geo, OFERTA_EDICIONS), unsafe_allow_html=True)


def oferta1s_pagina(pagina):
    """Catalunya (amb les províncies i els àmbits), Municipis o Districtes de Barcelona."""
    if pagina == "Catalunya":
        # L'edició es llegeix abans de pintar la barra perquè les llistes de territoris i d'apartats en depenen.
        edicio = oferta_edicio_triada("oferta_any_catalunya")
        dades = oferta_dades_edicio(oferta_dades_totals, edicio)
        prov_names = sorted(dades["PROVINCIA"].dropna().unique().tolist())
        ambit_names = sorted(dades["TERRITORI"].dropna().unique().tolist())
        es_territori = territori_triat("oferta_territori") in prov_names + ambit_names
        # Barra única: territori, apartat i edició.
        barra_of, panell = barra_seleccio()
        with panell:
            territori = selector_territori("oferta_territori", prov_names, ambit_names, _canvi_territori_oferta)
            if es_territori:
                triats = oferta_apartats("oferta_prov", ["Tipologia i qualitats", "Habitacions i lavabos"])
            else:
                apartat = tria_apartat("oferta_cat", ["Introducció"] + oferta1s_apartats_zona(edicio))
            _tria_edicio("oferta_any_catalunya")
        tanca_panell_indicador(barra_of)
        if es_territori:
            oferta1s_territori(dades, territori, prov_names, edicio, triats)
        else:
            oferta1s_catalunya(dades, edicio, apartat)

    if pagina == "Municipis":
        barra_of, panell = barra_seleccio()
        edicio = oferta_edicio_triada("oferta_any_mun")
        dades = oferta_dades_edicio(oferta_dades_totals, edicio)
        with panell:
            mun_names = sorted(dades["Municipi"].dropna().unique().tolist())
            # Un municipi que té oferta en una edició i no en l'altra es queda triat en canviar d'any.
            _mun_triat = st.session_state.get("_mem_oferta_mun_sel")
            if _mun_triat and _mun_triat not in mun_names and _mun_triat in set(oferta_dades_totals["Municipi"].dropna()):
                mun_names = sorted(mun_names + [_mun_triat])
            municipi = selectbox_amb_memoria("Municipi", mun_names, "oferta_mun_sel", "Barcelona", cerca=True, label_visibility="collapsed")
            triats = oferta_apartats("oferta_mun", oferta1s_apartats_zona(edicio))
            _tria_edicio("oferta_any_mun")
        tanca_panell_indicador(barra_of)

        oferta_titol_seccio(f"Municipi de {municipi}")
        if municipi not in set(dades["Municipi"].dropna()):
            st.info(f"No hi ha oferta d'obra nova a {municipi} a l'edició {edicio}.")
        else:
            st.write(oferta_text_resum_mun_dis(dades, municipi, "Municipi", edicio), unsafe_allow_html=True)
            oferta1s_detall_zona(oferta_filtra_geo(dades, "Municipi", municipi), "Municipis", municipi, edicio, triats)

    if pagina == "Districtes de Barcelona":
        barra_of, panell = barra_seleccio()
        edicio = oferta_edicio_triada("oferta_any_dis")
        dades = oferta_dades_edicio(oferta_dades_totals, edicio)
        bcn = dades[(dades["Municipi"] == "Barcelona") & dades["Nom DIST"].notna()]
        dis_names = sorted(bcn["Nom DIST"].unique().tolist())
        # Com als municipis: un districte sense oferta en una edició es queda triat en canviar d'any.
        dis_guardat = st.session_state.get("_mem_oferta_dis_sel")
        if dis_guardat and dis_guardat not in dis_names:
            dis_names = sorted(dis_names + [dis_guardat])
        with panell:
            districte, triats = None, []
            if dis_names:
                districte = selectbox_amb_memoria("Districte", dis_names, "oferta_dis_sel", dis_names[0], cerca=True, label_visibility="collapsed")
                triats = oferta_apartats("oferta_dis", oferta1s_apartats_zona(edicio))
            _tria_edicio("oferta_any_dis")
        tanca_panell_indicador(barra_of)

        if not dis_names:
            oferta_titol_seccio("Districtes de Barcelona")
            st.warning("No hi ha districtes de Barcelona disponibles a la base de dades.")
        elif districte not in set(bcn["Nom DIST"]):
            oferta_titol_seccio(f"Districte de {districte}")
            st.info(f"No hi ha oferta d'obra nova a {districte} a l'edició {edicio}.")
        else:
            oferta_titol_seccio(f"Districte de {districte}")
            oferta1s_mostra_text_informe("districtes_barcelona", edicio)
            st.write(oferta_text_resum_mun_dis(dades[dades["Municipi"] == "Barcelona"], districte, "Nom DIST", edicio), unsafe_allow_html=True)
            oferta1s_detall_zona(oferta_filtra_geo(dades, "Nom DIST", districte), "Districtes de Barcelona", districte, edicio, triats)


def oferta1s_catalunya(dades, edicio, apartat):
    oferta_marca_apartat()
    oferta_titol_seccio("Catalunya")

    if apartat == "Introducció":
        st.write(oferta_text_resum_cat(dades, edicio), unsafe_allow_html=True)
        oferta1s_mostra_text_informe("introduccio", edicio)
        oferta1s_graella([("Mapa provincial de l'oferta d'habitatges", oferta_mapa_provincial_oferta(dades, shapefile_mun)),
                          ("Mapa municipal de l'oferta d'habitatges", oferta_mapa_municipal_oferta(dades, shapefile_mun)),
                          ("Nombre d'habitatges en oferta per província a Catalunya", oferta_grafic_provincies(dades)),
                          ("Nombre d'habitatges en oferta per municipis a Catalunya", oferta_grafic_top_municipis(dades))])

    if apartat == "Característiques":
        st.write("Principals tipologies dels habitatges en oferta segons el nombre de dormitoris i banys.")
        oferta1s_mostra_text_informe("tipologies", edicio)
        st_plotly_chart(oferta1s_grafic_principals_tipologies(dades), use_container_width=True, responsive=True)

    if apartat == "Qualitats i equipaments":
        oferta_mostra("Qualitats i equipaments dels habitatges en oferta", oferta1s_grafic_qualitats_equipaments(dades))

    if apartat == "Preus i superfícies":
        r = oferta_resum_basic(dades)
        st.write(f"""
        <p>
        La mitjana de la superfície útil dels habitatges en venda és de {oferta_format_num(r['superficie'],1)} m², amb un preu mitjà de {oferta_format_num(r['preu'],0)} € i un preu mitjà de {oferta_format_num(r['preum2'],0)} €/m² útil.
        Els gràfics mostren aquests indicadors per tipologia i nombre de dormitoris.
        </p>
        """, unsafe_allow_html=True)
        oferta1s_graella([("Preu mitjà per tipologia d'habitatge (€)", oferta1s_grafic_mitjanes(dades, "Preu mitjà", "Preu mitjà")),
                          ("Preu per m² útil per tipologia d'habitatge (€/m² útil)", oferta1s_grafic_mitjanes(dades, "Preu m2 útil", "Preu per m² útil")),
                          ("Superfície útil per tipologia d'habitatge (m² útil)", oferta1s_grafic_mitjanes(dades, "Superfície útil", "Superfície útil"))])
        if edicio == OFERTA_EDICIONS[0]:   # la taula resum, que amb l'altra edició és a la comparativa
            taula = _oferta_amb_promocions(oferta1s_taula_comparativa("Catalunya", None, [edicio]), "Catalunya", None, [edicio])
            st.markdown(taula_html_es(taula, precision=0), unsafe_allow_html=True)

    if apartat == oferta1s_apartat_comparativa():
        anys = " i ".join(OFERTA_EDICIONS)
        st.write(f"<p>La comparativa es calcula a partir de les dades deduplicades dels dos semestres analitzats ({anys}). La lectura s'ha de fer com una comparació entre semestres equivalents.</p>", unsafe_allow_html=True)
        oferta1s_mostra_text_informe("territori", edicio)
        st.markdown("**Variació anual dels principals indicadors per tipologia d'habitatge**")
        st.markdown(oferta_targetes_evolucio(oferta_df_final, "Catalunya", None, OFERTA_EDICIONS), unsafe_allow_html=True)
        taula = _oferta_amb_promocions(oferta1s_taula_comparativa("Catalunya", None, OFERTA_EDICIONS), "Catalunya", None, OFERTA_EDICIONS)
        st.markdown(taula_html_es(taula, precision=0), unsafe_allow_html=True)
        st.markdown(oferta_filedownload(taula, f"Estudi_oferta_Catalunya_APCE_{'_'.join(OFERTA_EDICIONS)}.xlsx"), unsafe_allow_html=True)


def oferta1s_territori(dades, geo, prov_names, edicio, triats):
    """Fitxa d'una província o d'un àmbit."""
    es_provincia = geo in prov_names
    nivell, columna = ("Províncies", "PROVINCIA") if es_provincia else ("Àmbits territorials", "TERRITORI")
    oferta_titol_seccio(f"Província de {geo}" if es_provincia else OFERTA_TITOL_AMBIT.get(geo, f"Àmbit de {geo}"))
    oferta1s_mostra_text_informe("provincies" if es_provincia else "ambits", edicio)
    st.markdown(oferta_text_resum_geo(dades, geo, columna, edicio))
    periodes = oferta_comparables(edicio)
    taula = _oferta_amb_promocions(oferta1s_taula_comparativa(nivell, geo, periodes), nivell, geo, periodes)
    st.markdown(taula_html_es(taula, precision=0), unsafe_allow_html=True)
    st.markdown(oferta_filedownload(taula, f"Estudi_oferta_APCE_{geo}.xlsx"), unsafe_allow_html=True)

    df_geo = oferta_filtra_geo(dades, columna, geo)
    oferta_marca_apartat()
    if "Tipologia i qualitats" in triats:
        oferta1s_graella([("Proporció d'habitatges segons tipologia", oferta1s_grafic_tipologia_donut(df_geo)),
                          ("Qualitats i equipaments dels habitatges en oferta", oferta1s_grafic_qualitats_equipaments(df_geo))])
    if "Habitacions i lavabos" in triats:
        oferta1s_graella([("Habitatges a la venda segons nombre d'habitacions", oferta1s_grafic_dormitoris(df_geo)),
                          ("Habitatges a la venda segons nombre de lavabos", oferta1s_grafic_lavabos(df_geo))])


if selected == "Estudi d'Oferta Obra Nova":
    info_hab = OFERTA_HABITATGES.stat()
    oferta_signatura = (str(OFERTA_HABITATGES), info_hab.st_mtime_ns, info_hab.st_size)
    oferta_dades_totals = oferta_carregant_dades(*oferta_signatura)
    oferta_df_final = oferta_construir_df_final(oferta_dades_totals)

    # Nombre de promocions: font independent, es carrega i
    # s'agrega un sol cop per rerun. Si falla, les taules d'habitatges han de seguir
    # funcionant igual -- vegeu oferta_integrar_promocions i _oferta_amb_promocions.
    oferta_promocions_df, oferta_promocions_error = oferta_promocions_disponibles()
    oferta_promocions_agg = (
        oferta_construir_df_promocions(oferta_promocions_df)
        if oferta_promocions_df is not None else None
    )

    def _oferta_amb_promocions(taula_hab, nivell, geo, periodes_visibles):
        """taula_hab amb el bloc PROMOCIONS afegit si la font està disponible; si no,
        taula_hab tal qual amb un avís discret. Un problema amb promocions mai amaga
        ni trenca la taula d'habitatges (decisió tancada del pla)."""
        if oferta_promocions_agg is None:
            st.caption(f"Nombre de promocions no disponible: {oferta_promocions_error}")
            return taula_hab
        try:
            return oferta_integrar_promocions(taula_hab, oferta_promocions_agg, nivell, geo, periodes_visibles)
        except Exception as e:
            st.caption(f"Nombre de promocions no disponible: {e}")
            return taula_hab

    def _tria_edicio(clau):
        return selector_any(clau, OFERTA_EDICIONS, len(OFERTA_EDICIONS) - 1, etiqueta=False)

    if OFERTA_ES_1S and oferta_selected != "Mapa interactiu":   # el mapa és el mateix a totes dues plantilles
        oferta1s_pagina(oferta_selected)
        oferta_selected = None

    if oferta_selected == "Catalunya":
        # L'edició es llegeix abans de pintar la barra perquè les llistes de territoris i d'apartats en depenen.
        dades = oferta_dades_edicio(oferta_dades_totals, oferta_edicio_triada("oferta_any_catalunya"))
        prov_names = sorted(dades["PROVINCIA"].dropna().unique().tolist())
        ambit_names = sorted(dades["TERRITORI"].dropna().unique().tolist())
        if territori_triat("oferta_territori") in prov_names + ambit_names:
            oferta_selected = "Províncies i àmbits"

    if oferta_selected == "Catalunya":
        # Barra única: territori, apartat i edició.
        barra_of, panell = barra_seleccio()
        _apartats = ["Introducció"] + oferta_apartats_zona(oferta_edicio_triada("oferta_any_catalunya"))
        with panell:
            selector_territori("oferta_territori", prov_names, ambit_names, _canvi_territori_oferta)
            apartat = tria_apartat("oferta_cat", _apartats)
            selected_edition = _tria_edicio("oferta_any_catalunya")
        tanca_panell_indicador(barra_of)
        oferta_marca_apartat()
        oferta_titol_seccio("Catalunya")

        dades = oferta_dades_edicio(oferta_dades_totals, selected_edition)

        if apartat == "Introducció":
            st.write(oferta_text_resum_cat(dades, selected_edition), unsafe_allow_html=True)

            mapa_left, mapa_right = st.columns((1, 1))
            with mapa_left:
                oferta_mostra("Mapa provincial de l'oferta d'habitatges", oferta_mapa_provincial_oferta(dades, shapefile_mun))
            with mapa_right:
                oferta_mostra("Mapa municipal de l'oferta d'habitatges", oferta_mapa_municipal_oferta(dades, shapefile_mun))

            left_col, right_col = st.columns((1, 1))
            with left_col:
                oferta_mostra("Nombre d'habitatges en oferta per província a Catalunya", oferta_grafic_provincies(dades))
            with right_col:
                oferta_mostra("Nombre d'habitatges en oferta per municipis a Catalunya", oferta_grafic_top_municipis(dades))

        oferta_mostra_descripcio(oferta_dades_totals, None, "Catalunya", selected_edition, [apartat])

        if apartat == "Preus i superfícies":
            historic = _oferta_amb_promocions(
                oferta_taula_comparativa(oferta_df_final, "Catalunya", None, OFERTA_EDICIONS),
                "Catalunya", None, OFERTA_EDICIONS,
            )
            oferta_preus_catalunya(dades, selected_edition, historic)

        if apartat == "Comparativa 2025–2026":
            periodes = oferta_comparables(selected_edition)
            st.markdown(f"**Variació interanual · {periodes[0]} i {periodes[1]}**")
            st.markdown(oferta_targetes_evolucio(oferta_df_final, "Catalunya", None, periodes), unsafe_allow_html=True)
            taula_cat = _oferta_amb_promocions(
                oferta_taula_comparativa(oferta_df_final, "Catalunya", None, periodes), "Catalunya", None, periodes
            )
            st.markdown(taula_html_es(taula_cat, precision=0), unsafe_allow_html=True)
            st.markdown(oferta_filedownload(taula_cat, f"Estudi_oferta_Catalunya_APCE_{periodes[0]}_{periodes[1]}.xlsx"), unsafe_allow_html=True)

    if oferta_selected == "Províncies i àmbits":
        # La mateixa barra que la de tot Catalunya (dades, territoris i edició ja llegits a dalt).
        barra_of, panell = barra_seleccio()
        with panell:
            selected_geo = selector_territori("oferta_territori", prov_names, ambit_names, _canvi_territori_oferta)
            triats = oferta_apartats("oferta_prov", list(OFERTA_BLOCS))
            selected_edition = _tria_edicio("oferta_any_catalunya")
        tanca_panell_indicador(barra_of)
        selected_option = "Províncies" if selected_geo in prov_names else "Àmbits territorials"
        columna_geo = "PROVINCIA" if selected_option == "Províncies" else "TERRITORI"

        if selected_option == "Províncies":
            oferta_titol_seccio(f"Província de {selected_geo}")
        else:
            oferta_titol_seccio(OFERTA_TITOL_AMBIT.get(selected_geo, f"Àmbit de {selected_geo}"))
        st.markdown(oferta_text_resum_geo(dades, selected_geo, columna_geo, selected_edition))
        nivell_geo = "Àmbits territorials" if selected_option == "Àmbits territorials" else "Províncies"
        _periodes_geo = oferta_comparables(selected_edition)
        taula_geo = _oferta_amb_promocions(
            oferta_taula_comparativa(oferta_df_final, nivell_geo, selected_geo, _periodes_geo),
            nivell_geo, selected_geo, _periodes_geo,
        )
        st.markdown(taula_html_es(taula_geo, precision=0), unsafe_allow_html=True)
        st.markdown(oferta_filedownload(taula_geo, f"Estudi_oferta_APCE_{selected_geo}.xlsx"), unsafe_allow_html=True)

        oferta_marca_apartat()
        oferta_mostra_descripcio(oferta_dades_totals, columna_geo, selected_geo, selected_edition, triats)

    if oferta_selected in ("Comarques", "Corones"):
        es_comarca = oferta_selected == "Comarques"
        camp = "Comarca" if es_comarca else "Corona"
        clau = "oferta_comarca" if es_comarca else "oferta_corona"
        base = oferta_dades_totals
        if es_comarca:
            base = oferta_afegir_comarques(base, maestro_mun)
        edicio = oferta_edicio_triada(clau + "_periode")
        opcions = base.loc[base["Període"] == edicio, camp].dropna().unique().tolist()
        guardat = st.session_state.get("_mem_" + clau)
        if guardat and guardat not in opcions and guardat in set(base[camp].dropna()):
            opcions.append(guardat)
        if es_comarca:
            opcions.sort()
        else:
            ordre = ["Barcelona", "Primera corona", "Segona corona", "Tercera corona", "Quarta corona", "Cinquena corona"]
            opcions = [c for c in ordre if c in opcions]
        barra_of, panell = barra_seleccio()
        with panell:
            zona = selectbox_amb_memoria(camp, opcions, clau, "Barcelonès" if es_comarca else "Primera corona",
                                         cerca=True, label_visibility="collapsed") if opcions else None
            triats = oferta_apartats(clau, list(OFERTA_BLOCS))
            edicio = _tria_edicio(clau + "_periode")
        tanca_panell_indicador(barra_of)
        oferta_marca_apartat()
        if zona is None:
            st.info(f"No hi ha dades per a {edicio}.")
        else:
            oferta_titol_seccio(f"{camp} · {zona}" if es_comarca else f"Corones metropolitanes · {zona}")
            oferta_mostra_descripcio(base, camp, zona, edicio, triats)

    if oferta_selected == "Municipis":
        barra_of, panell = barra_seleccio()
        edicio = oferta_edicio_triada("oferta_any_mun")
        dades = oferta_dades_edicio(oferta_dades_totals, edicio)
        with panell:
            mun_names = sorted(dades["Municipi"].dropna().unique().tolist())
            # Mantenim el municipi quan una edició no té oferta.
            _mun_triat = st.session_state.get("_mem_oferta_mun_sel")
            if (_mun_triat and _mun_triat not in mun_names
                    and _mun_triat in set(oferta_dades_totals["Municipi"].dropna())):
                mun_names = sorted(mun_names + [_mun_triat])
            selected_mun_oferta = selectbox_amb_memoria("Municipi", mun_names, "oferta_mun_sel", "Barcelona", cerca=True, label_visibility="collapsed")
            triats = oferta_apartats("oferta_mun", oferta_apartats_zona(edicio))
            selected_edition = _tria_edicio("oferta_any_mun")
        tanca_panell_indicador(barra_of)

        oferta_titol_seccio(f"Municipi de {selected_mun_oferta}")
        if selected_mun_oferta not in set(dades["Municipi"].dropna()):
            st.info(f"No hi ha oferta d'obra nova a {selected_mun_oferta} a l'edició {selected_edition}.")
        else:
            st.write(oferta_text_resum_mun_dis(dades, selected_mun_oferta, "Municipi", selected_edition), unsafe_allow_html=True)

            df_geo = oferta_filtra_geo(dades, "Municipi", selected_mun_oferta)
            oferta_detall_zona(df_geo, oferta_df_final, "Municipis", selected_mun_oferta, selected_edition, triats)

    if oferta_selected == "Districtes de Barcelona":
        barra_of, panell = barra_seleccio()
        edicio = oferta_edicio_triada("oferta_any_dis")
        dades = oferta_dades_edicio(oferta_dades_totals, edicio)
        bcn = dades[(dades["Municipi"] == "Barcelona") & dades["Nom DIST"].notna()].copy()
        dis_names = sorted(bcn["Nom DIST"].dropna().unique().tolist())
        dis_guardat = st.session_state.get("_mem_oferta_dis_sel")
        if dis_guardat and dis_guardat not in dis_names:
            dis_names = sorted(dis_names + [dis_guardat])
        with panell:
            selected_dis, triats = None, []
            if dis_names:
                selected_dis = selectbox_amb_memoria("Districte", dis_names, "oferta_dis_sel", dis_names[0], cerca=True, label_visibility="collapsed")
                triats = oferta_apartats("oferta_dis", oferta_apartats_zona(edicio))
            selected_edition = _tria_edicio("oferta_any_dis")
        tanca_panell_indicador(barra_of)

        if not dis_names:
            oferta_titol_seccio("Districtes de Barcelona")
            st.warning("No hi ha districtes de Barcelona disponibles a la base de dades.")
        elif selected_dis not in set(bcn["Nom DIST"]):
            oferta_titol_seccio(f"Districte de {selected_dis}")
            st.info(f"No hi ha oferta d'obra nova a {selected_dis} a l'edició {selected_edition}.")
        else:
            oferta_titol_seccio(f"Districte de {selected_dis}")
            st.write(oferta_text_resum_mun_dis(dades[(dades["Municipi"] == "Barcelona")], selected_dis, "Nom DIST", selected_edition), unsafe_allow_html=True)

            df_geo = oferta_filtra_geo(dades, "Nom DIST", selected_dis)
            oferta_detall_zona(df_geo, oferta_df_final, "Districtes de Barcelona", selected_dis, selected_edition, triats)

    if oferta_selected == "Mapa interactiu":
        oferta_seccio_mapa_interactiu()

    mostra_font(FONTS_INDICADORS["Estudi d'Oferta"])
    baixa_a_apartat()

############################################################  BOTÓ "TORNAR A DALT" (sempre visible) ################################################
# Enllaç fix a baix a la dreta que porta a l'àncora #dalt del principi (desplaçament suau).
# Fora de tots els blocs "if selected==...": es renderitza sempre, independentment de la pestanya activa.
st.markdown('<a href="#dalt" class="boto-amunt" title="Tornar a dalt" aria-label="Tornar a dalt">↑</a>', unsafe_allow_html=True)

############################################################  IDIOMA DEL DOCUMENT ################################################
# L'index.html que serveix Streamlit declara <html lang="en">: els lectors de pantalla
# llegien el català amb fonètica anglesa i el navegador oferia traduir la pàgina.
# st.markdown no executa <script>, així que es fa des d'un component (un iframe del
# mateix origen que pot tocar el document pare). Va al final de tot perquè el seu
# contenidor, d'alçada zero, no deixi cap forat enmig del contingut.
components.html(
    "<script>try{window.parent.document.documentElement.lang='ca';}catch(e){}</script>",
    height=0,
)

# El botó "tornar a dalt" només apareix quan s'ha baixat. Mateix mecanisme que la
# línia de sobre: un component d'alçada zero que pot tocar el document pare, perquè
# st.markdown no executa <script>. Cada rerun de Streamlit reconstrueix el DOM, així
# que el temporitzador torna a enganxar l'escoltador i refresca l'estat; el guard
# del dataset evita que s'instal·li dues vegades.
components.html(
    """
<script>
(function () {
  var doc = window.parent && window.parent.document;
  if (!doc || !doc.body) { return; }
  if (doc.body.dataset.botoAmunt === "1") { return; }
  doc.body.dataset.botoAmunt = "1";
  var LLINDAR = 300;
  function contenidors() {
    var l = [doc.scrollingElement, doc.documentElement, doc.body,
             doc.querySelector('section.main'),
             doc.querySelector('[data-testid="stMain"]'),
             doc.querySelector('[data-testid="stAppViewContainer"]')];
    return l.filter(function (e) { return e; });
  }
  function desplacament() {
    var max = window.parent.scrollY || 0;
    contenidors().forEach(function (e) { if (e.scrollTop > max) { max = e.scrollTop; } });
    return max;
  }
  function actualitza() {
    var boto = doc.querySelector('.boto-amunt');
    if (boto) { boto.classList.toggle('amunt-oculta', desplacament() <= LLINDAR); }
  }
  function enganxa() {
    contenidors().forEach(function (e) {
      if (e.dataset && e.dataset.amuntScroll === "1") { return; }
      if (e.dataset) { e.dataset.amuntScroll = "1"; }
      e.addEventListener('scroll', actualitza, { passive: true });
    });
  }
  window.parent.addEventListener('scroll', actualitza, { passive: true });
  enganxa();
  actualitza();
  setInterval(function () { enganxa(); actualitza(); }, 400);
})();
</script>
""",
    height=0,
)
