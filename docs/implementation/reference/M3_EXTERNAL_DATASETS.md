# 人工标签自然场景数据的选择

首选先申请 RAF-DB basic 官方留出集，为 7 类表情提供多标注者参照；若需要验证未见场景，再用来源去重的 CAER-S 和小规模盲评。AffectNet 更适合单列 VA 以及同训练域内的可复验基准。只有能核验图像、近重复及身份边界时才能主张样本独立。

| 候选 | 人工标签、图像与访问成本 | 对当前实验的适用边界 |
|---|---|---|
| RAF-DB basic | 网络照片，姿态、遮挡与光照自然。全库约 3 万图，每图约 40 次标注，含五点。取 basic 七类，区分原图与低分辨率 aligned 版。通过 PRIS Lab 核实当前申请、研究单位资格及派生图使用条款 | Py-Feat 使用 RAF-DB 训练，模型卡将官方 test 标为留出；POSTER++ 有独立 RAF 权重但本项目使用 AffectNet-7。训练域与测试图重叠是不同问题。可分析评测器的有标签偏差 |
| AffectNet / AffectNet+ | 互联网搜索，原始尺寸与质量不一，约 44 万人工标注，含表情与 VA。按官方约定申请研究权限、指定研究人员和机构存储，官方当前通过 AffectNet+ 提供。剔除 contempt 和非有效表情，并报告剔除数 | 三个外部模型均接触 AffectNet。固定官方留出集和版本，适于比较域内准确率、VA 及类别偏差；单独列出训练与选模关系。高分辨率裁块更利于定位几何退化 |
| CAER-S | 原作者提供研究用约 13.5 GB 下载，约 7 万张电视节目帧，七类，光线和侧脸丰富，图像含上下文。访问前核对研究下载和存储条件、匿名图展示权限 | POSTER++ 有单独 CAER-S 权重，当前文件是 AffectNet 版；Py-Feat 训练包含影视数据 MELD，须查同节目/演员与近邻帧。剧集上下文标签和单张脸部可辨表情会分歧，宜盲评复核。按剧集、人物分组，以控制同演员和相邻帧依赖 |

原始数据与许可依据见 [RAF-DB 论文](https://openaccess.thecvf.com/content_cvpr_2017/papers/Li_Reliable_Crowdsourcing_and_CVPR_2017_paper.pdf)、[RAF-DB 实验室入口](http://www.whdeng.cn/RAF/model1.html)、[AffectNet 项目](https://mohammadmahoor.com/pages/databases/affectnet/)、[学术许可](https://mohammadmahoor.com/wp-content/uploads/2024/06/AffectNet-Agreement-v2.1-10May2024.pdf)、[CAER 作者页](https://caer-dataset.github.io/)及[采集与标注论文](https://openaccess.thecvf.com/content_ICCV_2019/papers/Lee_Context-Aware_Emotion_Recognition_Networks_ICCV_2019_paper.pdf)。RAF 实验室页面此次未能核实当前下载流程。AffectNet+ 当前申请表要求 PI、实验室经理或教授签署，学生需导师代申请；费用和等待时间未获确认。[官方申请表](https://mohammadmahoor.com/pages/databases/affectnetplus/forms/affectnetplus/)

申请人身份和机构签字待人工办理。此次未下载这些数据集。

## 后续实验

1. 批准访问后先冻结授权版本、官方 split、原始尺寸与脸框质量分布，统计七类映射、多脸、缺标签、模糊及几何失败。对照已知的 FER 训练库、M2 使用的 CelebA-HQ Train、Pins 身份与候选集做 exact hash、近重复和可能的同身份复核。预训练 SD1.5 和网络名人库难以穷尽追溯，把未核实的重叠单列。
2. 在预先指定的有标签原图上逐模型算混淆矩阵、balanced accuracy、macro-F1 及可靠性图；保持本次阈值，报告各置信子集的覆盖率和实际正确率。将“原图模型判错，匿名后仍判同类”单独列出。
3. 获准生成后，冻结相同样本、几何、生成设置和匿名档。人工原始标签可评估对原标签的恢复，但匿名图可能真正改变表情；抽取各类和隐私水平，盲化方法与预测，随机呈现原图和匿名图，请多位标注者独立标注并允许“不确定”。分开报告自动一致性、与原始人工标签一致性、匿名图独立标注一致性及人际一致性。
4. 优先按人物/剧集配对重采样，发布置信区间、覆盖率及失败清单摘要。跨模型稳健性以同方向的配对差、预先指定的近似等隐私比较及人工标签共同判断。数据与派生人脸的展示范围按取得的授权执行。
