"""
部位管理與資金配重模組 (Position Sizing & Capital Allocation Module)

核心實戰防衛規則 (mk_kama_mean 0/1 開關法則，奧坎剃刀架構):
1. 動能健康 (mk_kama_mean > 0.98):
   => 進場 100% 滿倉，不預設立場預設減倉。
2. 動能轉弱 / 空頭震盪 (mk_kama_mean <= 0.98):
   => 觸發環境風控開關，0% 倉位 (暫停交易，保留 100% 現金防禦)。

_0050data 參數說明:
    pandas Series，內容為 0050 已調整收盤價，僅保留作為報表參考資訊，
    不再作為進出場開關，以免在 -20% 附近反覆橫跳或長期空手。
"""

import pandas as pd
from pathlib import Path
import config

KAMA_BULL_THRESHOLD = 0.98

# ── 0050 資料載入工具 ─────────────────────────────────────
try: 
    _ETF_CSV = config.MARKET_DATA_DIR/"etf.csv"
except: 
    _ETF_CSV = Path(__file__).resolve().parent.parent.parent.parent / "market_data" / "data" / "etf.csv"


def load_0050_series(etf_path=None):
    """
    讀取 etf.csv 並回傳 0050 已調整收盤價 Series（index 為日期）。
    若讀取失敗則回傳空 Series。
    """
    path = Path(etf_path) if etf_path else _ETF_CSV
    try:
        df = pd.read_csv(path, parse_dates=['date'])
        s = df.set_index('date')['0050'].dropna()
        return s
    except Exception as e:
        print(f"[position_sizing] 警告：無法讀取 0050 資料 ({path}): {e}")
        return pd.Series(dtype=float)


def _return(_0050data):
    """
    判斷是否處於技術性熊市：0050 最新收盤價相對歷史高點回撤 ≥ 20%。
    回傳 float (負值表回撤)。
    """
    if _0050data is None or _0050data.empty:
        return 0.0
    drawdown = _0050data.iloc[-1] / _0050data.max() - 1.0   # 負值表回撤
    return drawdown


def get_position_scale(mk_val, _0050data=None):
    """
    根據全市場 KAMA 均溫 (market_kama_mean) 回傳股票進場資金配置比例 (pos_scale)
    回傳值: float (1.00 或 0.00)
    """
    mk_val = float(mk_val) if mk_val is not None else 1.01
    return 1.0 if mk_val > KAMA_BULL_THRESHOLD else 0.0


def get_market_regime(mk_val, _0050data=None):
    """
    取得結構化大盤多空環境與進場配給資訊
    """
    mk_val = float(mk_val) if mk_val is not None else 1.01
    is_bull = mk_val > KAMA_BULL_THRESHOLD
    bear_market = not is_bull
    _0050_return = f"{_return(_0050data) * 100:.2f}%"

    if bear_market:
        pos_scale = 0.00
        regime_label = f"動能轉弱 (mk_kama_mean <= {KAMA_BULL_THRESHOLD:.2f})"
        action_text = "暫停交易"
    else:
        pos_scale = 1.00
        regime_label = f"動能健康 (mk_kama_mean > {KAMA_BULL_THRESHOLD:.2f})"
        action_text = "滿倉入場"

    cash_ratio = 1.00 - pos_scale

    return {
        'mk_val': mk_val,
        'is_bull': is_bull,
        'bear_market': bear_market,
        'position_scale': pos_scale,
        'cash_ratio': cash_ratio,
        'regime_label': regime_label,
        'action_text': action_text,
        '_0050_return': _0050_return
    }


def format_allocation_report(mk_val=None, _0050data=None):
    """
    產生格式化的部位配重與資金操作文字方塊 (供 prediction / simulator 輸出用)
    """
    info = get_market_regime(mk_val, _0050data)
    
    lines = [
        "==========================================================================",
        "   [POSITION SIZING] 資金配重與防禦指示 (Capital Allocation Report)",
        "==========================================================================",
        f" * 全市場 mk_kama_mean : {info['mk_val']:.4f} (門檻 > {KAMA_BULL_THRESHOLD:.2f})",
        f" * 當前環境判定        : {info['regime_label']} (0050高點回撤參考: {info['_0050_return']})",
        f" * 具體操作建議        : {info['action_text']}",
        "==========================================================================\n",
    ]  
    return "\n".join(lines)