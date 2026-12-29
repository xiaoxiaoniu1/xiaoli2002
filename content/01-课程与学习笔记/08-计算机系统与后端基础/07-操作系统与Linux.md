# 操作系统与 Linux：面试问答

[[01-课程与知识笔记/07-双栈面试八股库/00-从这里开始|返回题目入口]] · 主读[小林 OS](https://xiaolincoding.com/os/)，Linux 行为查[man-pages](https://man7.org/linux/man-pages/)。

## 1. 进程和线程有什么区别？

进程拥有自己的虚拟地址空间和资源边界；同一进程中的线程共享地址空间及许多资源，但各自有执行状态与栈。共享让通信方便，也带来数据竞争；进程间通信则要显式通过管道、socket、共享内存等。Linux `fork` 的子进程拥有独立地址空间，物理页常通过写时复制延后复制。[pthreads](https://man7.org/linux/man-pages/man7/pthreads.7.html)、[fork](https://man7.org/linux/man-pages/man2/fork.2.html)

## 2. 用户态和内核态为什么要区分？

应用不能直接任意访问硬件和内核资源，读文件、发网络数据等通常经系统调用请求内核完成。系统调用有边界与成本，但性能瓶颈需看实际等待、复制和调度，不能把所有慢操作都归因于“切换开销”。[Linux `syscalls`](https://man7.org/linux/man-pages/man2/syscalls.2.html)

## 3. 虚拟内存只是“内存不够就用硬盘”吗？

不是。虚拟地址空间提供地址抽象、访问隔离与按需映射；缺页时可能映射已有物理页、读取文件或分配新页。Swap 只是可能的后备机制之一。排查内存问题需要区分进程虚拟大小、常驻内存、页缓存与换页。[Linux 内存概念](https://www.kernel.org/doc/html/latest/admin-guide/mm/concepts.html)

## 4. 阻塞、非阻塞与 I/O 多路复用分别说的是什么？

阻塞/非阻塞主要描述调用在当前条件未满足时是否等待；`epoll` 让一个线程等待多个已注册文件描述符的就绪事件，之后应用仍需自己读写。它不等于内核已经帮应用完成全部 I/O，也不能自动修复应用里的 CPU 阻塞。[epoll_wait](https://man7.org/linux/man-pages/man2/epoll_wait.2.html)

## 5. 死锁的典型条件和排查方法？

多个执行单元形成循环等待且资源不能被强制剥夺时，可能死锁。先记录线程转储、锁持有与等待关系，再考虑统一加锁顺序、缩小锁范围或超时；盲目提高线程数通常无法解除循环等待。[Java ThreadMXBean](https://docs.oracle.com/en/java/javase/21/docs/api/java.management/java/lang/management/ThreadMXBean.html)

## 6. 服务“卡住”时先看什么？

先确定是 CPU 高、内存压力、磁盘 I/O、网络等待还是锁等待；记录时间窗口与请求 ID，用 `ps`/`top`、`ss`、日志、线程/进程状态交叉验证。不要在没有证据时直接重启或只看一个指标。[Linux `proc`](https://man7.org/linux/man-pages/man5/proc.5.html)、[ss](https://man7.org/linux/man-pages/man8/ss.8.html)

## 7. 两个进程怎样通信？

同机可用管道、Unix domain socket 或共享内存，跨机器通常用网络 socket；选型看是否要双向通信、消息边界、持久性与吞吐。共享内存只共享数据，不自动解决同步；还需锁或其他协调机制。[Linux pipe](https://man7.org/linux/man-pages/man7/pipe.7.html)、[Unix domain socket](https://man7.org/linux/man-pages/man7/unix.7.html)

## 我的复述与排错证据

我亲手查看过的进程／端口／日志：  
一次阻塞或竞争实验：  
我仍说不清的 I/O 过程：  
下次要补：  
