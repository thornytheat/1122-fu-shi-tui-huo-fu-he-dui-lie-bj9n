"""抽验派单与交班区间。

从验包评分给出的放行建议里抽验：抽中机会对高额件倾斜但保留低额件机会，
复盘按各件抽中机会折算全班漏判金额；未结案按好件/错件两种可能给出上下界，
两端落在警戒线同一侧才签结论，晚到结案记录接着缩窄原区间。
"""
from .service import dispatch_sampling, settle_shift, narrow_with_closures

__all__ = ["dispatch_sampling", "settle_shift", "narrow_with_closures"]
