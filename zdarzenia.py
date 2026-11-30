"""Zdarzenia z obwieszczeń Ministra Zdrowia (zmiany cen i dopłat) -> korekta popytu.
Efekt na popyt = −elastyczność × zmiana dopłaty (lub ceny) × udział produktów. Elastyczność to ZAŁOŻENIE (nie estymacja)."""
import io
import numpy as np, pandas as pd

KOL = ['data_wejscia', 'sku_id', 'typ_zdarzenia', 'zmiana_proc']

def wczytaj(f):
    raw = open(f, 'rb').read() if isinstance(f, str) else f.getvalue()
    txt = raw.decode('utf-8-sig'); l0 = txt.split('\n')[0]
    z = pd.read_csv(io.StringIO(txt), sep=';' if l0.count(';') >= l0.count(',') else ',')
    miss = [k for k in KOL if k not in z.columns]
    if miss: raise ValueError('W pliku zdarzeń brakuje kolumn: ' + ', '.join(miss) + '.')
    z['data_wejscia'] = pd.to_datetime(z['data_wejscia']); z['zmiana_proc'] = pd.to_numeric(z['zmiana_proc'])
    z['udzial_produktow_proc'] = pd.to_numeric(z['udzial_produktow_proc'], errors='coerce').fillna(100.0) if 'udzial_produktow_proc' in z.columns else 100.0
    return z

def efekty(zd, ref, elast=0.3, horyzont=120):
    """Dla każdego SKU: najbliższe zdarzenie w horyzoncie (dni od 'ref'), jego efekt na popyt i opis.
    Dopłata pacjenta ma pierwszeństwo przed zmianą ceny (to ona zmienia koszt pacjenta); opcjonalna kolumna efekt_popytu_proc nadpisuje wzór."""
    z = zd.copy(); z['dni'] = (z['data_wejscia'] - pd.Timestamp(ref)).dt.days
    z = z[(z['dni'] >= 0) & (z['dni'] <= horyzont)]
    if z.empty: return pd.DataFrame(columns=['sku_id', 'data_wejscia', 'dni', 'efekt', 'opis'])
    z['efekt'] = z['efekt_popytu_proc'] / 100 if 'efekt_popytu_proc' in z.columns else -elast * z['zmiana_proc'] / 100 * z['udzial_produktow_proc'] / 100
    z['efekt'] = z['efekt'].clip(-0.5, 0.5); z['dop'] = z['typ_zdarzenia'].str.contains('doplat')
    out = []
    for sku, g in z.groupby('sku_id'):
        if g['dop'].any(): g = g[g['dop']]
        g = g[g['dni'] == g['dni'].min()]
        out.append(dict(sku_id=sku, data_wejscia=g['data_wejscia'].iloc[0], dni=int(g['dni'].iloc[0]), efekt=float(g['efekt'].sum()),
                        opis='; '.join(f"{t.replace('_', ' ')} {m:+.1f}%" for t, m in zip(g['typ_zdarzenia'], g['zmiana_proc']))))
    return pd.DataFrame(out)
