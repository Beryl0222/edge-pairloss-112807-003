# 跨工位对比损失的成对身份与延迟梯度

观察列为 view_id、part_id、mode、shard、row，以零号行起算。两模态取 image 和 depth，两边锚点均进入同一有效锚点均值。相似度是单位向量点积除以正温度，质量是指数。明确禁配按无向视角对表示，零向量为不可对齐。delta_alias 的两个工件 ID 属于同一组，批次内等价关系按当前确认版本取传递闭包。arrays 不含任何相似度、损失或梯度参考。 视角重传按首次成功且校验值完全相同接纳，不相同的重传需报告冲突。两模态来源密封后才构成稳定的有效锚点全集。  训练窗口如请求部分上游梯度，对应未请求锚点的上游量为零，仍保留封批时全局归约分母。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。测试检查同一批样本的协议约定。
