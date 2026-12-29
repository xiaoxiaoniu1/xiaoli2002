# Redis 与缓存：面试问答

[[01-课程与知识笔记/07-双栈面试八股库/00-从这里开始|返回题目入口]] · 主读[小林 Redis](https://xiaolincoding.com/redis/)，命令行为查[Redis 文档](https://redis.io/docs/latest/)。

## 1. Redis 的常见数据类型怎样选？

先按访问操作选结构：字符串适合值和计数，哈希适合对象字段，集合适合去重，排序集合适合按分值排序。数据类型的选择还要看元素数量、过期粒度和内存成本，不能把所有业务数据都塞进一个大 key。[Redis 数据类型](https://redis.io/docs/latest/develop/data-types/)

## 2. Cache Aside 怎样读写，为什么仍会有一致性窗口？

读请求先查缓存，未命中时查数据库并回填；写请求先修改主数据，再使对应缓存失效。并发读写可能出现旧值回填，删除失败也会留下脏值；可结合 TTL、重试和业务可接受的陈旧时间设计。缓存不是数据库事务的一部分。[Redis Cache Aside](https://redis.io/docs/latest/develop/use-cases/cache-aside/)

## 3. 穿透、击穿、雪崩有什么区别？

穿透是大量不存在的键反复落到数据库；击穿是单个热点键失效后并发回源；雪崩是大量键同时失效或缓存服务不可用导致集中回源。对应处理可考虑空值短缓存／入口限制、热点键请求合并、分散 TTL 和降级限流；每种措施要与数据更新频率和业务正确性权衡。[Redis 缓存文档](https://redis.io/docs/latest/develop/use-cases/cache-aside/)

## 4. TTL 过期和内存淘汰是一回事吗？

不是。TTL 表示键到期；内存淘汰是在达到 `maxmemory` 条件时按策略释放键。系统可能同时存在两种机制，也可能某个策略拒绝继续写入。排查“键消失”时看 TTL、内存限制与淘汰指标，不只看写代码。[Redis 淘汰策略](https://redis.io/docs/latest/reference/eviction/)

## 5. RDB 与 AOF 分别保存什么？

RDB 保存某时刻的数据快照；AOF 记录可重放的写入命令。二者可组合配置，但故障后允许丢失的时间窗口取决于实际持久化和同步设置，不能承诺零丢失。[Redis 持久化](https://redis.io/docs/latest/operate/oss_and_stack/management/persistence/)

## 6. `SET NX` 加锁就一定安全吗？

互斥获取只是第一步，还需设置租期、用唯一值标识锁持有者，并在释放时确认是自己的锁。业务执行超过租期后，原持有者继续写可能与新持有者冲突；数据库约束、幂等键或 fencing token 等要按业务正确性需求考虑。[Redis 分布式锁模式](https://redis.io/docs/latest/develop/use/patterns/distributed-locks/)

## 7. 主从复制、哨兵和 Cluster 分别解决什么？

复制让副本跟随主节点的数据变化，便于读扩展与冗余；Sentinel 负责监控和主从故障切换；Cluster 还把数据分片到多个节点。它们不能替代应用自己的幂等、数据备份与一致性需求分析。先看当前部署方式，再回答“故障时读到什么”。[Redis 复制](https://redis.io/docs/latest/operate/oss_and_stack/management/replication/)、[Sentinel](https://redis.io/docs/latest/operate/oss_and_stack/management/sentinel/)、[Cluster](https://redis.io/docs/latest/operate/oss_and_stack/management/scaling/)

## 8. ZSet 为什么适合排行榜？

排序集合给每个成员一个 score，能按分数取范围并更新分数。Redis 文档描述其实现结合哈希表与跳表，既能定位成员，也能维护排序；但排行榜还要先确定并列、更新时间窗口和回源规则。[Redis sorted sets](https://redis.io/docs/latest/develop/data-types/sorted-sets/)

## 9. 热 key 和大 key 分别会带来什么问题？

热 key 是访问量集中，可能让单节点或下游成为瓶颈；大 key 是单个值或集合过大，可能带来网络传输、删除及内存压力。先用实际访问率、大小和延迟定位，再考虑拆分、局部缓存、限流或分批处理；盲目增加 TTL 不一定解决。[Redis 大键与热点键排查](https://redis.io/docs/latest/operate/oss_and_stack/management/optimization/latency/)

## 10. 可重入分布式锁与普通 `SET NX` 有何差别？

可重入允许同一持有者在锁未释放时再次进入，通常需要记录持有者身份及重入次数；单个 `SET NX` 只解决首次互斥获取。即使用封装好的 Redisson 锁，也需考虑租期、持有者失联、下游幂等和锁保护范围。[Redisson 锁文档](https://redisson.pro/docs/data-and-services/locks-and-synchronizers/)、[Redis 分布式锁模式](https://redis.io/docs/latest/develop/use/patterns/distributed-locks/)

## 我的复述与缓存证据

一个实际 key 的用途与 TTL：  
一次缓存失效／并发反例：  
我能解释的指标或日志：  
下次要补：  
