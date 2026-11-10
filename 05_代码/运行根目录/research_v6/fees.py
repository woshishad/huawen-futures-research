"""SC2608历史手续费：按交易日区分开仓、平今、平昨；不伪造账户佣金。"""

from dataclasses import dataclass, asdict
from datetime import date
import math


@dataclass(frozen=True)
class Fees:
    """交易所一般交易标准加账户额外佣金；空值表示账户标准未确认。"""

    broker_open: float | None = None
    broker_close_today: float | None = None
    broker_close_yesterday: float | None = None

    def __post_init__(self):
        """佣金不可为负，不把返点或假设优惠算入实际手续费。"""
        for value in asdict(self).values():
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("账户加收必须是有限非负金额。")
        present = [v is not None for v in asdict(self).values()]
        if any(present) and not all(present):
            raise ValueError("填写账户加收时，开仓、平今、平昨三项均须明确。")

    @property
    def account_confirmed(self):
        """显式提供三项加收才允许标注为用户提供的账户口径。"""
        return self.broker_open is not None

    def exchange(self, trade_date, instrument="sc2608"):
        """只覆盖已核查的SC2608日期范围，拒绝外推到其他月份合约。"""
        day = date.fromisoformat(str(trade_date))
        if instrument.lower() != "sc2608" or not date(2026, 6, 15) <= day <= date(2026, 6, 25):
            raise ValueError("费率仅核查SC2608的2026-06-15至25，其他合约或日期须补充通知。")
        if day < date(2026, 6, 25):
            return {"open": 40., "close_today": 240., "close_yesterday": 40.}
        return {"open": 20., "close_today": 0., "close_yesterday": 20.}

    def rates(self, trade_date):
        """账户信息缺失时只能计算交易所成本下界，输出中必须保留该标志。"""
        values = self.exchange(trade_date)
        return {k: v + (getattr(self, "broker_" + k) or 0.) for k, v in values.items()}

    def round_trip(self, entry_trade_date, exit_trade_date):
        """夜盘按交易日而非自然日判断平今；收费取各成交对应交易日。"""
        if exit_trade_date < entry_trade_date:
            raise ValueError("平仓交易日不能早于开仓交易日。")
        entry = self.rates(entry_trade_date)["open"]
        kind = "close_today" if entry_trade_date == exit_trade_date else "close_yesterday"
        close = self.rates(exit_trade_date)[kind]
        return entry, close
