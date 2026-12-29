# MySQL 与 SQL：面试问答

[[01-课程与知识笔记/07-双栈面试八股库/00-从这里开始|返回题目入口]] · 主读[小林 MySQL](https://xiaolincoding.com/mysql/)，涉及版本行为时查[MySQL 8.4 手册](https://dev.mysql.com/doc/refman/8.4/en/)。

## 1. 索引为什么能加快查询？所有查询都该建索引吗？

索引维护了便于定位数据的结构，可减少适合条件的扫描量；InnoDB 常见 B-tree 索引对等值、范围和排序有帮助。但索引增加存储和写入维护成本，优化器也可能因数据分布或返回行数而选择不走索引。先看查询条件和 `EXPLAIN` 的访问方式、预估行数，再用实际运行验证。[MySQL 索引](https://dev.mysql.com/doc/refman/8.4/en/mysql-indexes.html)、[EXPLAIN](https://dev.mysql.com/doc/refman/8.4/en/explain.html)

## 2. 联合索引的“最左前缀”该怎么理解？

多列索引按列顺序组织，查询若能约束前导列，通常更容易利用它缩小扫描范围。能否同时用于过滤、排序或覆盖取决于具体谓词与执行计划，不能只背“有范围条件后面全失效”。把实际 SQL、索引列顺序和 `EXPLAIN` 放在一起判断。[MySQL 多列索引](https://dev.mysql.com/doc/refman/8.4/en/multiple-column-indexes.html)

## 3. 事务的 ACID 和 `autocommit` 怎样落到代码里？

事务把一组需要共同成功或失败的操作包在一个提交边界内；`autocommit` 开启时，单条语句通常各自提交。跨多条 SQL 的业务需显式事务，异常时回滚，并用约束阻止无效状态。不要认为所有 SQL 都可以回滚，部分 DDL 会导致隐式提交。[InnoDB 提交与回滚](https://dev.mysql.com/doc/refman/8.4/en/innodb-autocommit-commit-rollback.html)、[隐式提交](https://dev.mysql.com/doc/refman/8.4/en/implicit-commit.html)

## 4. RC 与 RR 的快照读有什么差别？

在 InnoDB 中，普通一致性读在 `READ COMMITTED` 下每次查询建立新的读视图；`REPEATABLE READ` 下同一事务通常复用首次一致性读的视图。锁定读、更新和插入的行为另看锁与当前数据，不能简单说“RR 下绝不可能发生任何幻读”。用两个连接、明确的事务边界复现，比背一句话可靠。[InnoDB 隔离级别](https://dev.mysql.com/doc/refman/8.4/en/innodb-transaction-isolation-levels.html)

## 5. MVCC 的旧版本从哪里来？锁还需要吗？

InnoDB 的聚簇索引记录带有事务和回滚指针等信息，可借助 undo log 重构旧版本，供一致性读使用。更新冲突、唯一性约束和锁定读仍需要锁；MVCC 不等于“事务之间都不互相阻塞”。[InnoDB 多版本](https://dev.mysql.com/doc/refman/8.4/en/innodb-multi-versioning.html)、[锁类型](https://dev.mysql.com/doc/refman/8.4/en/innodb-locking.html)

## 6. 慢查询先怎么排查？

先拿到实际 SQL、参数、耗时与返回量，核对是否存在 N+1、过量读取或不合适的 JOIN；再看 `EXPLAIN`、索引、统计信息与锁等待。不要只凭“用了索引”判断一定快，也不要未经测量就加缓存。[MySQL EXPLAIN](https://dev.mysql.com/doc/refman/8.4/en/explain.html)、[性能模式](https://dev.mysql.com/doc/refman/8.4/en/performance-schema.html)

## 7. undo log、redo log、binlog 各做什么？

undo 信息支持事务回滚和一致性读的旧版本；InnoDB redo log 记录重做所需变化，支撑崩溃恢复；binlog 属于服务器级二进制日志，常用于复制与按日志恢复。它们的写入和提交顺序关系需要结合 MySQL 实际配置理解，不能把三者说成同一份日志。[InnoDB undo](https://dev.mysql.com/doc/refman/8.4/en/innodb-undo-logs.html)、[redo](https://dev.mysql.com/doc/refman/8.4/en/innodb-redo-log.html)、[binary log](https://dev.mysql.com/doc/refman/8.4/en/binary-log.html)

## 8. 回表与覆盖索引分别是什么意思？

若二级索引找到了候选记录，但查询还需要索引中没有的列，InnoDB 需要再访问聚簇索引对应的行，通常称为回表。若所需列都能由索引提供，则可能用覆盖索引避免读表数据。要结合执行计划确认，不能为覆盖所有查询而无节制地加宽索引。[MySQL 索引使用](https://dev.mysql.com/doc/refman/8.4/en/mysql-indexes.html)、[InnoDB 查询优化](https://dev.mysql.com/doc/refman/8.4/en/optimizing-innodb-queries.html)

## 9. “索引失效”是不是指数据库完全不用索引？

它常被用来笼统描述查询未按预期用某个索引，原因可能是谓词写法、列顺序、类型转换、选择性或优化器成本判断。先看 `EXPLAIN` 的访问路径、过滤比例和实际耗时；有时全表扫描反而合理。不要凭一条口诀判断所有 SQL。[MySQL EXPLAIN](https://dev.mysql.com/doc/refman/8.4/en/explain.html)

## 我的复述与 SQL 证据

我写过的 JOIN／事务实验：  
一条 SQL 的执行计划前后对比：  
我还解释不清的锁或快照问题：  
下次要读：  
