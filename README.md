# pairwise-runner-chunk-streaming

## 领域

游戏、图形与多媒体

## 主题

无尽跑酷区块流送与对象池回收

## 说明

生成回收分队列、区块状态快照、整数种子派生。

初始状态下 `game/runner.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
