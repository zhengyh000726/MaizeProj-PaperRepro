"""自定义/缝合模块（custom & hybrid modules）。

本项目所有新增的"缝合"模块统一放在这个目录，不再往 block.py 里堆。目录内每个模块
一个文件，保持与论文一一对应，方便单独复现与消融。

新增一个模块的固定四步：
    1. 在本目录新建 ``<module>.py``，实现 ``nn.Module``（尽量复用 ``ultralytics.nn.modules``
       里的 ``Conv``/``C3k2`` 等基础件，避免重复实现）；
    2. 在本文件的 import 与 ``__all__`` 中导出；
    3. 在 ``ultralytics/nn/tasks.py`` 顶部 import，并把类名加入 ``parse_model`` 的
       ``base_modules`` 集合（单输入、c1→c2 结构）或单独写 ``elif`` 分支
       （多输入 / 特殊通道推导）；
    4. 在 ``ultralytics/cfg/models/26/`` 下复制一份 yaml，替换目标层。

当前模块：
    - PGSA / PGSA_SPPF: Pyramid-Gated Strip Attention，SPPF 的即插即用替代
      （条带注意力核心借鉴 LSKA [Lau & Li] 的可分离大核思想，采用无膨胀双条带形式，
      与 SPPF 的多尺度金字塔聚合集成；论文方法名 PGSA-SPPF）。
      LSKA / SPPF_LSKA 作为历史别名保留，仅用于加载旧 checkpoint / 旧 yaml。
    - CoAtt / PSCABlock / C2PSCA: C2PSA 的坐标注意力变体（Attention -> CoAtt），
      签名与 C2PSA 一致，可直接替换第 10 层。
"""

from .c2psca import C2PSCA, CoAtt, PSCABlock
from .lska import PGSA, PGSA_SPPF
from .lska import LSKA, SPPF_LSKA  # 历史别名（加载旧权重/旧 yaml 用）

__all__ = ("PGSA", "PGSA_SPPF", "LSKA", "SPPF_LSKA", "CoAtt", "PSCABlock", "C2PSCA")
