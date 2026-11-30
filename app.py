import io
import numpy as np, pandas as pd, streamlit as st, altair as alt
import second_life as sl, asystent as asy, zdarzenia as zdz
import datetime
from copilot import (brakujace_kolumny_symulacji, wczytaj_dane, do_tygodni, trenuj_i_prognozuj, metryki, mape, symuluj, podsumowanie, rekomendacje, roi)

st.set_page_config(page_title='AI Navigator', page_icon='🧭', layout='wide')
st.markdown("""
<style>
.block-container{padding-top:4.5rem;max-width:1400px}
#MainMenu, footer{visibility:hidden}
.nav-header{background:linear-gradient(110deg,#2F2F2F 0%,#474747 100%);color:#FFFFFF;padding:26px 32px;border-radius:14px;margin-bottom:18px}
.nav-header h1{color:#FFFFFF;font-size:2rem;line-height:1.3;margin:0;padding:0;letter-spacing:.3px}
.nav-header p{color:#D5D8DB;margin:6px 0 0 0;font-size:1rem}
.nav-chip{display:inline-block;background:rgba(0,157,225,.20);color:#8AD6F7;border:1px solid rgba(0,157,225,.55);padding:2px 12px;border-radius:999px;font-size:.78rem;margin:10px 8px 0 0}
[data-testid="stMetric"]{background:#FFFFFF;border:1px solid #DADDE0;border-left:5px solid #009DE1;border-radius:10px;padding:14px 18px;box-shadow:0 1px 2px rgba(16,36,58,.05)}
[data-testid="stMetricLabel"]{color:#6B7075}
[data-testid="stMetricValue"]{color:#2B2B2B;font-weight:700}
.stTabs [data-baseweb="tab-list"]{gap:6px;border-bottom:2px solid #DADDE0}
.stTabs [data-baseweb="tab"]{font-weight:600;color:#6B7075;padding:10px 18px}
.stTabs [aria-selected="true"]{color:#0077B0}
.stTabs [data-baseweb="tab-highlight"]{background-color:#009DE1;height:3px}
[data-testid="stSidebar"]{background:#FFFFFF;border-right:1px solid #DADDE0}
h2,h3{color:#2B2B2B;font-weight:700}
[data-testid="stDataFrame"]{border:1px solid #DADDE0;border-radius:10px}
.stButton>button,.stDownloadButton>button{border-radius:8px;font-weight:600}
</style>
<div class="nav-header"><h1>AI Navigator</h1>
<p>Inteligentne rekomendacje zapasów i ich wpływ na wynik finansowy – pilotaż NEUCA: prognoza popytu, symulacja AS-IS vs AI, ROI i ratowanie leków zagrożonych przeterminowaniem.</p>
<span class="nav-chip">Dane syntetyczne</span><span class="nav-chip">Człowiek decyduje</span><span class="nav-chip">Pilotaż: 30 SKU</span></div>
""", unsafe_allow_html=True)

# ---------- dane wejściowe ----------
with st.sidebar:
    st.header('1. Dane')
    zrodlo = st.radio('Źródło danych', ['Przykładowe (syntetyczne)', 'Własne pliki CSV'])
    if zrodlo == 'Własne pliki CSV':
        f_h = st.file_uploader('Historia popytu (min. ok. 1 rok)', type='csv')
        f_t = st.file_uploader('Okres bieżący / testowy (z kolumnami zapasów)', type='csv')
    else:
        f_h, f_t = 'dane/neuca_gadki_30sku_historia_2lata.csv', 'dane/neuca_gadki_30sku_180d.csv'
    st.caption('Wymagane kolumny: date, sku_id, sku_name, category, demand_units. Plik bieżący dodatkowo: stock_start, stock_end, on_order_units, delivered_units, days_to_expiry_oldest, lead_time_days, lead_time_sigma, fulfillment_rate, shelf_life_days, is_deficit, price_pln, unit_cost_pln.')
    st.header('2. SECOND LIFE (partie)')
    f_p = st.file_uploader('Partie z terminami ważności (CSV, sieć magazynów) – opcjonalnie', type='csv')
    st.caption('Bez pliku używane są przykładowe, syntetyczne partie dla 3 magazynów (stan na 27.12.2025).')
    st.header('3. Zdarzenia MZ')
    f_z = st.file_uploader('Zdarzenia z obwieszczeń MZ (CSV) – opcjonalnie', type='csv')
    uw_z = st.checkbox('Uwzględnij zdarzenia MZ', value=True)
    with st.expander('Założenia zdarzeń MZ'):
        el_z = st.slider('Elastyczność popytu na zmianę dopłaty', 0.0, 1.0, 0.3, 0.05)
        hor_z = st.number_input('Horyzont zdarzeń (dni od końca danych)', 0, 365, 120, 10)
        okno_z = st.number_input('Okno wpływu na zamówienia (dni)', 0, 120, 30, 5)
    st.caption('Bez pliku używane zdarzenia z obwieszczenia MZ z 1.04.2026 (zmiany cen i dopłat). Elastyczność to założenie, nie estymacja. Kolumny: data_wejscia, sku_id, typ_zdarzenia, zmiana_proc.')

if f_h is None or f_t is None:
    st.info('Wgraj oba pliki CSV w panelu bocznym albo wybierz dane przykładowe.'); st.stop()

@st.cache_data(show_spinner='Wczytuję dane i trenuję model…')
def policz(h_bytes, t_bytes):
    h, t = wczytaj_dane(io.BytesIO(h_bytes), io.BytesIO(t_bytes))
    wh, wt = do_tygodni(h), do_tygodni(t)
    te, sez, _ = trenuj_i_prognozuj(wh, wt)
    return h, t, te, sez

def bajty(f): return open(f, 'rb').read() if isinstance(f, str) else f.getvalue()
try:
    hist, test, te, sez = policz(bajty(f_h), bajty(f_t))
except Exception as e:
    st.error(f'Nie udało się przetworzyć danych: {e}'); st.stop()

mag = ', '.join(sorted(test['magazine'].dropna().astype(str).unique())) if 'magazine' in test.columns else 'nie podano (brak kolumny magazine)'
st.markdown(f"**Wczytane dane:** magazyn **{mag}** · {test['sku_id'].nunique()} SKU · historia {hist['date'].min():%d.%m.%Y}–{hist['date'].max():%d.%m.%Y} · okres bieżący {test['date'].min():%d.%m.%Y}–{test['date'].max():%d.%m.%Y}")

ref_data = pd.Timestamp(test['date'].max()); zd_ef = pd.DataFrame(columns=['sku_id', 'data_wejscia', 'dni', 'efekt', 'opis'])
if uw_z:
    try: zd_ef = zdz.efekty(zdz.wczytaj(f_z if f_z is not None else 'dane/zdarzenia.csv'), ref_data, el_z, hor_z)
    except Exception as e: st.warning(f'Zdarzenia MZ pominięte: {e}')

@st.cache_data(show_spinner='Symulacja AS-IS vs AI (30 przebiegów)…')
def sym(h_bytes, t_bytes):
    h, t, te_, _ = policz(h_bytes, t_bytes)
    return symuluj(h, t, te_, n_sim=30)
brak = brakujace_kolumny_symulacji(test); wynik = None
if brak:
    st.info('Prognoza popytu działa, ale rekomendacje, symulacja i ROI wymagają w pliku bieżącym dodatkowych kolumn: ' + ', '.join(brak) + '.')
else:
    try:
        wynik = sym(bajty(f_h), bajty(f_t)); pod = podsumowanie(wynik)
    except Exception as e:
        st.warning(f'Symulacja niedostępna dla tych danych: {e}'); wynik = None


def opis_wyniku(m):
    d = m['LightGBM'] - m['MA4']  # >0: MA4 lepsza
    if abs(d) < 1: return 'Na tych danych MA4 i model ML są porównywalne – różnica poniżej 1 pp mieści się w szumie jednego podziału train/test.'
    if d >= 1: return f'Na tych danych prosta średnia MA4 jest lepsza od LightGBM o {d:.1f} pp.'
    return f'Na tych danych LightGBM jest lepszy od MA4 o {-d:.1f} pp (jeden podział train/test – wynik wymaga potwierdzenia).'

tab1, tab2, tab3, tab4, tab5 = st.tabs(['Prognoza popytu', 'Rekomendacje', 'AS-IS vs AI', 'ROI', 'SECOND LIFE'])

# ---------- 1. prognoza ----------
with tab1:
    m = metryki(te); c = st.columns(3)
    for col, (k, v) in zip(c, m.items()): col.metric(f'MAPE – {k}', f'{v}%')
    st.caption(f'Prognoza na tydzień do przodu, {te.week.nunique()} tygodni testowych, {te.sku_id.nunique()} SKU. SKU sezonowych (reguła z danych uczących): {len(sez)}. ' + opis_wyniku(m))
    sku = st.selectbox('SKU', te.sort_values('sku_name').sku_name.unique())
    d = te[te.sku_name == sku].set_index('week')[['demand', 'ma4', 'lgb']].rename(columns={'demand': 'Rzeczywisty popyt', 'ma4': 'MA4', 'lgb': 'LightGBM'})
    import altair as alt
    dl = d.reset_index().melt('week', var_name='Seria', value_name='popyt')
    st.altair_chart(alt.Chart(dl).mark_line().encode(x=alt.X('week:T', title='Tydzień'), y=alt.Y('popyt:Q', title='Popyt (szt. na tydzień)'),
        color=alt.Color('Seria:N', scale=alt.Scale(domain=['Rzeczywisty popyt', 'MA4', 'LightGBM'], range=['#474747', '#009DE1', '#F29100']), legend=alt.Legend(orient='top', title=None)),
        strokeDash=alt.StrokeDash('Seria:N', scale=alt.Scale(domain=['Rzeczywisty popyt', 'MA4', 'LightGBM'], range=[[1, 0], [5, 3], [5, 3]]), legend=None)), width='stretch')
    kat = te.groupby('category').apply(lambda x: pd.Series({'MA4': mape(x.demand, x.ma4), 'LightGBM': mape(x.demand, x.lgb)}), include_groups=False).round(1)
    st.subheader('MAPE wg kategorii (%)'); 
    kl = kat[['MA4', 'LightGBM']].reset_index().melt('category', var_name='Model', value_name='mape')
    st.altair_chart(alt.Chart(kl).mark_bar().encode(x=alt.X('category:N', title=None, axis=alt.Axis(labelAngle=-90)), xOffset='Model:N',
        y=alt.Y('mape:Q', title='MAPE (%)', scale=alt.Scale(domain=[0, 40], nice=False)),
        color=alt.Color('Model:N', scale=alt.Scale(domain=['MA4', 'LightGBM'], range=['#009DE1', '#F29100']), legend=alt.Legend(orient='top', title=None))), width='stretch')

# ---------- 2. rekomendacje ----------
with tab2:
    try:
        if brak: raise ValueError('wymagane są dodatkowe kolumny w pliku bieżącym (lista w komunikacie nad zakładkami)')
        kor = {r_.sku_id: 1 + r_.efekt for r_ in zd_ef.itertuples() if r_.dni <= okno_z}
        rek = rekomendacje(test, te, korekta=kor)
        if len(zd_ef):
            zm = {r_.sku_id: f"{r_.opis} od {r_.data_wejscia:%d.%m.%Y}: popyt {r_.efekt*100:+.1f}%" + ('' if r_.dni <= okno_z else ' (poza oknem – tylko ostrzeżenie)') for r_ in zd_ef.itertuples()}
            rek['zdarzenie_MZ'] = rek.sku_id.map(zm).fillna('-')
        c = st.columns(4)
        c[0].metric('Do zamówienia', int((rek.rekomendacja == 'ZAMÓW').sum())); c[1].metric('Do wstrzymania / zmniejszenia', int(rek.rekomendacja.str.startswith('WSTRZ').sum()))
        c[2].metric('SKU z ryzykiem', int((rek.ryzyko != '-').sum())); c[3].metric('Wartość zapasu (zł)', f"{rek.wartosc_zapasu_zl.sum():,.0f}".replace(',', ' '))
        filtr = st.multiselect('Pokaż rekomendacje', sorted(rek.rekomendacja.unique()), default=sorted(rek.rekomendacja.unique()))
        st.dataframe(rek[rek.rekomendacja.isin(filtr)], width="stretch", hide_index=True)
        st.download_button('Pobierz rekomendacje (CSV)', rek.to_csv(index=False).encode('utf-8-sig'), 'rekomendacje.csv', 'text/csv')
        if len(zd_ef):
            with st.expander(f'Zdarzenia MZ w horyzoncie {hor_z} dni ({len(zd_ef)} SKU)'):
                st.dataframe(zd_ef.assign(efekt_popytu_proc=(zd_ef.efekt * 100).round(1), data_wejscia=zd_ef.data_wejscia.dt.strftime('%d.%m.%Y'), uwzgledniony_w_zamowieniach=np.where(zd_ef.dni <= okno_z, 'tak', 'nie (poza oknem)'))
                             [['sku_id', 'opis', 'data_wejscia', 'dni', 'efekt_popytu_proc', 'uwzgledniony_w_zamowieniach']], width='stretch', hide_index=True)
                st.caption('Efekt = −elastyczność × zmiana dopłaty × udział produktów (założenie). Zdarzenia dalsze niż okno wpływu nie zmieniają zamówień, ale ostrzegają planistę; w SECOND LIFE są uwzględnione w horyzoncie ważności partii.')
        st.caption('Reguła: punkt zamówienia = prognoza × czas dostawy (z poprawką na zawodność dostawcy) + zapas bezpieczeństwa (95% obsługi). Ryzyko przeterminowania: zapas nie rozejdzie się przed końcem ważności najstarszej partii (<90 dni).')
    except Exception as e:
        st.warning(f'Rekomendacje niedostępne: {e}')

# ---------- 3. AS-IS vs AI ----------
with tab3:
    if wynik is None: st.info('Brak wyników symulacji.')
    else:
        a, b = pod.loc['ASIS'], pod.loc['AI']; c = st.columns(3)
        c[0].metric('Średni zapas (zł)', f'{b.zapas_sr_zl:,.0f}'.replace(',', ' '), f'{(b.zapas_sr_zl/a.zapas_sr_zl-1)*100:.0f}% vs AS-IS', delta_color='inverse')
        c[1].metric('Fill rate', f'{b.fill_rate*100:.1f}%', f'{(b.fill_rate-a.fill_rate)*100:+.1f} pp vs AS-IS')
        c[2].metric('Utracona marża (zł)', f'{b.utracona_marza_zl:,.0f}'.replace(',', ' '), f'{b.utracona_marza_zl-a.utracona_marza_zl:,.0f}'.replace(',', ' '), delta_color='inverse')
        tp = pod.rename(index={'ASIS': 'AS-IS', 'AI': 'AI'}).loc[['AS-IS', 'AI']].copy()
        tp['fill_rate'] = (tp['fill_rate'] * 100).round(1).astype(str) + '%'
        tp = tp.round({'zapas_sr_zl': 0, 'odpisy_zl': 0, 'utracona_marza_zl': 0}).astype({'zapas_sr_zl': int, 'odpisy_zl': int, 'utracona_marza_zl': int})
        tp.columns = ['Średni zapas (zł)', 'Odpisy (zł)', 'Utracona marża (zł)', 'Fill rate']
        st.dataframe(tp, width="stretch")
        kz = wynik.pivot_table(index='category', columns='scenariusz', values='zapas_sr_zl', aggfunc='sum').rename(columns={'ASIS': 'AS-IS'}).round(0)[['AS-IS', 'AI']]
        st.subheader('Średnia wartość zapasu wg kategorii (zł)'); 
        kzl = kz.reset_index().melt('category', var_name='Scenariusz', value_name='zapas')
        st.altair_chart(alt.Chart(kzl).mark_bar().encode(x=alt.X('category:N', title=None, axis=alt.Axis(labelAngle=-90)), xOffset='Scenariusz:N',
            y=alt.Y('zapas:Q', title='Zapas (zł)', scale=alt.Scale(zero=True)),
            color=alt.Color('Scenariusz:N', scale=alt.Scale(domain=['AS-IS', 'AI'], range=['#8A8F94', '#009DE1']), legend=alt.Legend(orient='top', title=None))), width='stretch')
        st.caption('AS-IS to założony proces (stała średnia popytu, duże partie, bez uwzględnienia dostawcy), a nie dane NEUCA. Ten sam popyt i te same losowania dostaw w obu scenariuszach; wynik = średnia z 30 przebiegów. '
                   'Odpisy w oknie 180 dni nie różnią się (krótki okres wobec terminów ważności).')

# ---------- 4. ROI ----------
with tab4:
    if wynik is None: st.info('Brak wyników symulacji.')
    else:
        st.subheader('Założenia (możesz zmieniać)')
        sc = {'Ostrożny': (.06, .04, .70, .50, 0.0, 100000, 25000), 'Bazowy': (.08, .07, .85, .75, 0.0, 70000, 18000), 'Optymistyczny': (.10, .10, 1.0, 1.0, .20, 50000, 12000)}
        wyb = st.radio('Scenariusz startowy', list(sc), index=1, horizontal=True); p = sc[wyb]
        c1, c2, c3, c4 = st.columns(4)
        kk = c1.slider('Koszt kapitału (%/rok)', 0.0, 15.0, p[0]*100, 0.5) / 100; ku = c2.slider('Pozostały koszt utrzymania zapasu (%)', 0.0, 20.0, p[1]*100, 0.5) / 100
        re = c3.slider('Realizacja redukcji zapasu (%)', 0, 100, int(p[2]*100), 5) / 100; om = c4.slider('Odzyskana marża z braków (%)', 0, 100, int(p[3]*100), 5) / 100
        c5, c6, c7, c8 = st.columns(4)
        uo = c5.slider('Unikane odpisy (% odpisów z danych)', 0, 100, int(p[4]*100), 5) / 100; wd = c6.number_input('Koszt wdrożenia (zł)', 0, 1000000, p[5], 5000)
        ut = c7.number_input('Koszt utrzymania (zł/rok)', 0, 500000, p[6], 1000); dy = c8.slider('Stopa dyskontowa (%)', 1.0, 15.0, 8.0, 0.5) / 100
        odp = float((test.expired_writeoff_units * test.unit_cost_pln).sum()) if 'expired_writeoff_units' in test else 0.0
        dni = test['date'].nunique()
        r = roi(a.zapas_sr_zl - b.zapas_sr_zl, a.utracona_marza_zl - b.utracona_marza_zl, odp,
                dict(koszt_kapitalu=kk, koszt_utrzymania=ku, realizacja=re, odzysk_marzy=om, unikane_odpisy=uo, wdrozenie=wd, utrzymanie=ut, dyskonto=dy), dni)
        c = st.columns(4); fm = lambda x: f'{x:,.0f}'.replace(',', ' ')
        c[0].metric('Korzyść roczna (zł)', fm(r['rocznie'])); c[1].metric('NPV 3 lata (zł)', fm(r['npv'])); c[2].metric('ROI 3 lata', f"{r['roi_3l']*100:.0f}%")
        c[3].metric('Okres zwrotu', f"{r['zwrot_lata']:.1f} lat" if np.isfinite(r['zwrot_lata']) else 'brak zwrotu')
        kb = pd.Series({'Koszt kapitału': r['korzysci']['kapital'], 'Koszt utrzymania zapasu': r['korzysci']['utrzymanie_zapasu'], 'Odzyskana marża': r['korzysci']['marza'], 'Unikane odpisy': r['korzysci']['odpisy']})
        st.subheader('Struktura korzyści rocznych (zł)'); st.bar_chart(kb)
        st.caption(f"Maksymalny koszt wdrożenia przy NPV = 0: {fm(r['maks_wdrozenie'])} zł. Marża brutto NEUCA ok. 11,5% (raport III kw. 2025); koszty wdrożenia i pozostałe parametry to założenia własne. Wynik dotyczy pilotażu jednego magazynu.")

        # ---------- wrażliwość i niepewność ----------
        st.divider(); st.subheader('Wrażliwość wyniku na założenia')
        base = dict(koszt_kapitalu=kk, koszt_utrzymania=ku, realizacja=re, odzysk_marzy=om, unikane_odpisy=uo, wdrozenie=wd, utrzymanie=ut, dyskonto=dy)
        da_, dm_ = a.zapas_sr_zl - b.zapas_sr_zl, a.utracona_marza_zl - b.utracona_marza_zl
        f_npv = lambda z: roi(da_, dm_, odp, z, dni)['npv']
        klucze = [('koszt_kapitalu', 'Koszt kapitału', 0), ('koszt_utrzymania', 'Koszt utrzymania zapasu', 1), ('realizacja', 'Realizacja redukcji zapasu', 2), ('odzysk_marzy', 'Odzysk marży z braków', 3),
                  ('unikane_odpisy', 'Unikane odpisy', 4), ('wdrozenie', 'Koszt wdrożenia', 5), ('utrzymanie', 'Koszt utrzymania rocznie', 6)]
        zakres = {k: (min(v[i] for v in sc.values()), max(v[i] for v in sc.values())) for k, _, i in klucze}
        npv0 = f_npv(base); wr = []
        for k, nazwa, i in klucze:
            lo, hi = zakres[k]; w = [f_npv({**base, k: lo}), f_npv({**base, k: hi})]
            wr.append(dict(Założenie=nazwa, od=min(w), do=max(w), rozpietosc=abs(w[0] - w[1])))
        wr = pd.DataFrame(wr).sort_values('rozpietosc', ascending=False)
        tor = alt.Chart(wr).mark_bar(color='#009DE1').encode(y=alt.Y('Założenie:N', sort=list(wr['Założenie']), title=None, axis=alt.Axis(labelLimit=320)), x=alt.X('od:Q', title='NPV 3 lata (zł)'), x2='do:Q')
        lin = alt.Chart(pd.DataFrame({'x': [npv0]})).mark_rule(color='#474747', strokeDash=[4, 3]).encode(x='x:Q')
        st.altair_chart(tor + lin, width='stretch')
        st.caption(f'Każde założenie zmieniane osobno między wartością ostrożną a optymistyczną (pozostałe jak w suwakach); linia = NPV przy bieżących suwakach ({fm(npv0)} zł). Im dłuższy pasek, tym mocniej założenie decyduje o wyniku.')
        st.subheader('Zakres wyniku (symulacja Monte Carlo założeń)')
        rng = np.random.default_rng(42); N = 3000
        def los(k):
            lo, hi = zakres[k]; mo = min(max(base[k], lo), hi)
            return rng.triangular(lo, mo, hi, N) if hi > lo else np.full(N, lo)
        S_ = {k: los(k) for k, _, _ in klucze}
        sam = np.array([f_npv({**base, **{k: S_[k][j] for k in S_}}) for j in range(N)])
        q10, q50, q90 = np.percentile(sam, [10, 50, 90]); pm = st.columns(4)
        pm[0].metric('NPV P10 (zł)', fm(q10)); pm[1].metric('NPV P50 (zł)', fm(q50)); pm[2].metric('NPV P90 (zł)', fm(q90)); pm[3].metric('Szansa NPV > 0', f'{(sam > 0).mean() * 100:.0f}%')
        st.altair_chart(alt.Chart(pd.DataFrame({'npv': sam})).mark_bar(color='#009DE1').encode(x=alt.X('npv:Q', bin=alt.Bin(maxbins=40), title='NPV 3 lata (zł)'), y=alt.Y('count()', title='Liczba losowań')), width='stretch')
        st.caption('3000 losowań; każde założenie losowane z rozkładu trójkątnego między wartością ostrożną a optymistyczną (moda = suwak). To niepewność założeń, nie popytu: dane symulacji (jeden magazyn, 180 dni) pozostają stałe.')

# ---------- 5. SECOND LIFE ----------
with tab5:
    st.subheader('SECOND LIFE: ratowanie wartości leków zagrożonych przeterminowaniem')
    st.caption('Które partie nie zdążą się sprzedać przed końcem ważności (reguła FEFO, bieżące tempo popytu), kiedy działać i gdzie przenieść zapas w sieci – po uwzględnieniu kosztów. Planista zatwierdza plan; transfer i wstrzymanie partii wymagają akceptacji QA (GDP).')
    try:
        partie = pd.read_csv(f_p) if f_p is not None else pd.read_csv('dane/partie_siec.csv')
        if len(zd_ef):
            partie = partie.copy(); mp = zd_ef.set_index('sku_id')
            partie['efekt_popytu'] = partie['sku_id'].map(mp['efekt']).fillna(0.0); partie['dni_do_zdarzenia'] = partie['sku_id'].map(mp['dni']).fillna(0).astype(int)
            st.caption(f"Zdarzenia MZ zmieniają prognozowany popyt dla {int((mp.efekt.abs() > 0).sum())} SKU (po dacie wejścia w życie) – uwzględnione w ryzyku partii i w planie.")
        with st.expander('Założenia kosztowe i popytowe (własne – można zmieniać)'):
            c1, c2, c3, c4 = st.columns(4)
            par = dict(
                transport_dni=c1.number_input('Czas transferu (dni)', 0, 14, 2), transfer_stały_zl=c1.number_input('Koszt stały transferu (zł)', 0, 5000, 150, 10),
                transfer_chlod_zl=c2.number_input('Dopłata za łańcuch 2–8°C (zł)', 0, 5000, 150, 10), transfer_proc_wartosci=c2.slider('Koszt transferu (% wartości)', 0.0, 10.0, 1.5, 0.5) / 100,
                rabat=c3.slider('Rabat w promocji (%)', 0, 50, 20, 5) / 100, elastycznosc=c3.slider('Elastyczność popytu na rabat', 0.0, 4.0, 1.5, 0.1),
                zwrot_odzysk=c4.slider('Odzysk przy zwrocie (% kosztu)', 0, 100, 60, 5) / 100, zwrot_min_dni=c4.number_input('Min. dni do ważności dla zwrotu', 0, 365, 60, 5),
                min_dni_po_transferze=c1.number_input('Min. termin po transferze (dni)', 0, 90, 14))
            wacc = st.slider('Koszt kapitału WACC (%/rok) – do kosztu zamrożonego zapasu', 0.0, 15.0, 8.0, 0.5) / 100
        r, pl = sl.plan(partie, par); s = sl.podsumowanie(r, pl)
        c = st.columns(4); fm = lambda x: f'{x:,.0f}'.replace(',', ' ')
        c[0].metric('Partie zagrożone / obserwowane', f"{s['zagrozone']} / {s['obserwuj']}"); c[1].metric('Wartość zagrożona (zł)', fm(s['wartosc_zagrozona_zl']))
        c[2].metric('Wartość uratowana planem (zł)', fm(s['wartosc_uratowana_zl'])); c[3].metric('Udział uratowany', f"{s['udzial_uratowany']*100:.0f}%")
        zg = r[r.status == 'ZAGROŻONA']; kkap = float((zg.wartosc_zagrozona_zl * wacc * zg.dni_do_waznosci / 365).sum())
        c2_ = st.columns(3)
        c2_[0].metric('Koszt kapitału zamrożonego (zł)', fm(kkap)); c2_[1].metric('Łączny koszt bez działań (odpis + kapitał, zł)', fm(s['wartosc_zagrozona_zl'] + kkap))
        c2_[2].metric('Udział kapitału w koszcie bez działań', f"{kkap / (s['wartosc_zagrozona_zl'] + kkap) * 100:.0f}%" if s['wartosc_zagrozona_zl'] + kkap else '0%')
        st.caption('Koszt kapitału = wartość zagrożonych partii × WACC × dni do końca ważności / 365: koszt alternatywny zamrożenia gotówki do terminu, jeśli nic nie zrobimy (nie wydatek). Plan uwalnia ten kapitał wcześniej.')
        if len(pl) == 0:
            st.success('Brak partii zagrożonych przeterminowaniem przy bieżącym tempie popytu.')
        else:
            st.markdown('**Plan działań do zatwierdzenia** (od najwyższej wartości zagrożonej)')
            v = pl.rename(columns={'magazyn': 'Magazyn', 'sku_name': 'Produkt', 'partia_id': 'Partia', 'dni_do_waznosci': 'Dni do ważności', 'szt_zagrozone': 'Szt. zagrożone',
                'wartosc_zagrozona_zl': 'Wartość zagrożona (zł)', 'akcja': 'Działanie', 'szt': 'Szt.', 'odzysk_zl': 'Odzysk (zł)', 'koszt_zl': 'Koszt (zł)', 'netto_zl': 'Netto (zł)',
                'termin_dzialania_dni': 'Działać w ciągu (dni)', 'zalozenie': 'Założenie'}).drop(columns=['sku_id'])
            st.dataframe(v, width='stretch', hide_index=True)
            st.download_button('Pobierz plan (CSV)', pl.to_csv(index=False).encode('utf-8-sig'), 'plan_second_life.csv', 'text/csv')
            g = r[r.status == 'ZAGROŻONA'].groupby('magazyn').wartosc_zagrozona_zl.sum().rename('Wartość zagrożona').to_frame().join(pl.groupby('magazyn').netto_zl.sum().rename('Uratowane planem')).fillna(0).reset_index().melt('magazyn', var_name='Miara', value_name='zl')
            st.altair_chart(alt.Chart(g).mark_bar().encode(x=alt.X('magazyn:N', title=None), xOffset='Miara:N', y=alt.Y('zl:Q', title='zł', scale=alt.Scale(zero=True)),
                color=alt.Color('Miara:N', scale=alt.Scale(domain=['Wartość zagrożona', 'Uratowane planem'], range=['#C8412B', '#009DE1']), legend=alt.Legend(orient='top', title=None))), width='stretch')
        ob = r[r.status == 'OBSERWUJ']
        if len(ob):
            st.markdown('**Do obserwacji** (zapas pokrywa ≥70% popytu do końca ważności – jeszcze bez straty, ale blisko granicy)')
            st.dataframe(ob[['magazyn', 'sku_name', 'partia_id', 'ilosc', 'dni_do_waznosci', 'popyt_dzienny']].rename(columns={'magazyn': 'Magazyn', 'sku_name': 'Produkt', 'partia_id': 'Partia', 'ilosc': 'Ilość', 'dni_do_waznosci': 'Dni do ważności', 'popyt_dzienny': 'Popyt dzienny (szt.)'}), width='stretch', hide_index=True)
        st.caption('Dane partii i wszystkie parametry kosztowe są syntetyczne/założone, nie pochodzą z NEUCA. Plan to rekomendacja: człowiek decyduje, a transfer i wstrzymanie partii wymagają akceptacji osoby odpowiedzialnej (QA).')

        # ---------- decyzje planisty i dziennik (człowiek decyduje) ----------
        st.divider(); st.subheader('Decyzje planisty i dziennik')
        POW = ['—', 'Brak akceptacji QA', 'Promocja niemożliwa (cena urzędowa / umowa)', 'Zapas potrzebny (kontrakt / przetarg)', 'Zmiana popytu / zdarzenie MZ', 'Koszt wyższy niż zakładany', 'Inny (opisz w uwagach)']
        if len(pl):
            base_ed = pl[['magazyn', 'sku_name', 'partia_id', 'akcja', 'szt', 'netto_zl']].reset_index(drop=True).copy()
            base_ed['Decyzja'] = 'Zatwierdzam'; base_ed['Powód (przy odrzuceniu/zmianie)'] = '—'; base_ed['Uwagi'] = ''
            ed = st.data_editor(base_ed, hide_index=True, width='stretch', key=f"sl_dec_{len(pl)}_{int(pl.netto_zl.sum())}", disabled=['magazyn', 'sku_name', 'partia_id', 'akcja', 'szt', 'netto_zl'],
                column_config={'Decyzja': st.column_config.SelectboxColumn(options=['Zatwierdzam', 'Odrzucam', 'Zmieniam'], required=True),
                               'Powód (przy odrzuceniu/zmianie)': st.column_config.SelectboxColumn(options=POW, required=True),
                               'magazyn': 'Magazyn', 'sku_name': 'Produkt', 'partia_id': 'Partia', 'akcja': 'Działanie AI', 'szt': 'Szt.', 'netto_zl': 'Netto (zł)'})
            kz1, kz2 = st.columns([2, 1]); kto = kz1.text_input('Planista (imię i nazwisko)', key='sl_kto')
            if kz2.button('Zapisz decyzje w dzienniku', disabled=not kto.strip()):
                zle = ed[(ed['Decyzja'] != 'Zatwierdzam') & (ed['Powód (przy odrzuceniu/zmianie)'] == '—')]
                if len(zle): st.error(f'Podaj powód dla {len(zle)} decyzji „Odrzucam/Zmieniam”.')
                else:
                    nowe = ed.copy(); nowe['planista'] = kto.strip(); nowe['data'] = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
                    st.session_state['dziennik'] = pd.concat([st.session_state.get('dziennik', pd.DataFrame()), nowe], ignore_index=True)
                    st.success(f'Zapisano {len(nowe)} decyzji w dzienniku tej sesji (aplikacja nie składa zamówień ani transferów).')
        dz = st.session_state.get('dziennik')
        if dz is not None and len(dz):
            zg_ = dz[dz['Decyzja'] == 'Zatwierdzam']; nz_ = dz[dz['Decyzja'] != 'Zatwierdzam']
            d1, d2, d3, d4 = st.columns(4)
            d1.metric('Decyzje w dzienniku', len(dz)); d2.metric('Zgodność z rekomendacją AI', f"{len(zg_) / len(dz) * 100:.0f}%")
            d3.metric('Netto zatwierdzone (zł)', fm(zg_['Netto (zł)'].sum())); d4.metric('Netto odrzucone / zmienione (zł)', fm(nz_['Netto (zł)'].sum()))
            if len(nz_):
                pw = nz_['Powód (przy odrzuceniu/zmianie)'].value_counts().rename_axis('Powód').reset_index(name='Liczba')
                st.markdown('**Dlaczego człowiek nadpisuje AI**')
                st.altair_chart(alt.Chart(pw).mark_bar(color='#009DE1').encode(y=alt.Y('Powód:N', sort='-x', title=None), x=alt.X('Liczba:Q', title='Liczba decyzji', axis=alt.Axis(tickMinStep=1))), width='stretch')
            with st.expander('Pełny dziennik decyzji'):
                st.dataframe(dz, width='stretch', hide_index=True)
            st.download_button('Pobierz dziennik decyzji (CSV)', dz.to_csv(index=False).encode('utf-8-sig'), 'dziennik_decyzji.csv', 'text/csv')
            st.caption('Dziennik istnieje tylko w tej sesji przeglądarki; w produkcji trafiałby do systemu z audytem. Powody nadpisań to sygnał do poprawy reguł AI.')

        # ---------- asystent planisty ----------
        st.divider(); st.subheader('Asystent planisty')
        tryb = st.radio('Tryb asystenta', ['Demo (reguły, bez klucza)', 'LLM (Claude API)'], horizontal=True, key='sl_tryb')
        klucz = None
        if tryb.startswith('LLM'):
            try: klucz = st.secrets['ANTHROPIC_API_KEY']
            except Exception: klucz = None
            if not klucz: klucz = st.text_input('Klucz API (tylko na czas sesji, nie jest zapisywany)', type='password', key='sl_klucz') or None
            st.caption('W trybie LLM pytania i wyniki narzędzi są wysyłane do zewnętrznego dostawcy modelu. Tu dane są syntetyczne; przy danych firmowych wymagana jest zgoda zgodna z polityką spółki. Liczby w odpowiedzi pochodzą z narzędzi, a asystent je kontroluje.')
        else:
            st.caption('Tryb demo odpowiada regułami na podstawie tych samych narzędzi i tabel, co tryb LLM. Przykłady: „podsumuj sieć”, „dlaczego trastuzumab w Ołtarzewie”, „co jeśli rabat 30%”, „partie do obserwacji”.')
        hist_ch = st.session_state.setdefault('sl_chat', [])
        for m in hist_ch:
            with st.chat_message(m['role']): st.markdown(m['content'])
        pyt = st.chat_input('Zapytaj asystenta o partie, działania lub scenariusze…', key='sl_pyt')
        if pyt:
            hist_ch.append({'role': 'user', 'content': pyt})
            try:
                if tryb.startswith('LLM'):
                    if not klucz: raise ValueError('podaj klucz API albo przełącz na tryb demo.')
                    import anthropic
                    odp, wyn = asy.odpowiedz_llm([dict(role=m['role'], content=m['content']) for m in hist_ch[:-1]], pyt, partie, par, anthropic.Anthropic(api_key=klucz))
                else:
                    odp, wyn = asy.odpowiedz_demo(pyt, partie, par)
                sp = asy.liczby_spoza_narzedzi(odp, wyn)
                if sp: odp += '\n\n⚠️ Uwaga: liczby ' + ', '.join(f'{x:g}' for x in sp) + ' nie pochodzą z wyników narzędzi – sprawdź je w tabeli planu.'
            except Exception as e:
                odp = f'Asystent niedostępny: {e}'
            hist_ch.append({'role': 'assistant', 'content': odp}); st.rerun()
    except Exception as e:
        st.warning(f'SECOND LIFE niedostępny: {e}')
