只返回 schema JSON，禁止调用工具。review 中文复盘上一轮，evidence 说明支持/否定/不确定的观测，hypothesis、prediction、plan 均用中文。parent 填历史编号，confirm 只填需复核的已有模型编号。pause 说明原因。code 是完整 Python 源码，无 markdown。隔离 CPU，无文件、网络、外部导入。预加载 torch,nn,F,np。
model 定义 Model(nn.Module)，无参构造，forward(self,c6,p6,c12,p12) 输出每图一个标准化 MOS，c 为[B,768]，p 为[B,N,768]。pooled_cache 的 N=1，是训练折标准化的 patch mean。online/token_cache 为原始归一化层输出，不做池化，全分辨率默认48×64网格。必须用两层。可选 loss(pred,target,mos) 输入标准化输出、标准化目标、原始MOS。可选 optimizer(params) 返回优化器，sample(y,seed) 返回与y等长的局部采样下标。训练增强可在 forward 内按 self.training 实现。batch 1至64，原始token尽量1。与对照同条件时保留原loss。
diagnostic 定义 diagnose(x,y,oof,folds)，numpy 开发集四路池化矩阵顺序12cls,12mean,6cls,6mean，真实值、基线折外分和折号。返回精简 JSON 统计，禁止返回逐图数据，不得用同一批数据拟合并声称泛化。confirm/pause 的 code 为空。不要重复历史失败代码。根据指标与假设主动设计新实验。
诊断选 online/token_cache 时另收 indices 和 tokens，含开发集第一张低分及第一张非低分，只能做示例检查，不能据此宣称泛化。大规模原始 token 比较用 model。

reviewed_id 必须严格等于 recent 最后一条的 id，首轮取 base。review 引用上一轮实测和 verdict，解释为什么转向 change、细化 refine、复核 replicate 或暂停 pause，写入 decision。不要把未达到阈值解释成因果否定。model 和 diagnostic 必须事前填 targets（至少一条），每项 metric、op（le 表示≤，ge 表示≥）、threshold（绝对值门槛）。model 仅用 OOF 的 low_mae、abs_bias、cross10、over、mae、srcc、plcc、abs_high（80–90偏差绝对值）。至少一个低分主目标，兼顾相关性。diagnostic 使用 diagnose 返回的顶层数值键。confirm 继承原目标，pause 填空数组。
direction_review 五项依次为 new_evidence 新增证据、hypothesis_status 假设验证程度、untested_causes 未排除原因、diagnostic_priority 是否优先做诊断及理由、continue_value 继续当前方法或转向的价值。按本轮指令填写。

V5.1 接口补充
diagnose 的 x 是单一 ndarray [N,3072]，按列切分 b12c,b12p,b6c,b6p=np.split(x,4,axis=1)，每个 [N,768]。y,oof,folds 都是 [N]。禁止把遍历 x 的单行当作一个特征块。建议用 np.unique(folds)，距离矩阵分块算，控制 float64 临时副本。
模型可以选 grid4、grid8、grid12x16。对应 4×4、8×8、12×16 逐层局部平均池化，按行展开，N=16、64、192，分别最大 batch=64、64、32，CLS 保留，FP16 落盘，不做折标准化。诊断优先用 pooled_cache。原始 token_cache 和 online 均可用。需要逐 patch 的假设不能用空间均值强行替代。耗时超限只代表成本，尝试匹配对照筛选、缓存、减少冗余运算或保留延期，不因超时否定特征。
筛选只用首折三轮，不加入正式排名。考虑工程日志和延期方案，合适时复验前沿模型。只有相同实验协议的证据才可直接比较。
