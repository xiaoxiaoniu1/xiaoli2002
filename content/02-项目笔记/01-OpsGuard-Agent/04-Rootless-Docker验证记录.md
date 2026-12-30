<!-- AIOPS-HISTORY-NOTICE:BEGIN -->
> 历史讲义与实测记录，原日期、提交、结果和个人填写区完整保留。当前实验见[[02-项目实战笔记/OpsGuard-Agent/00-学习路线与进度|AIOps 项目入口]]；以下旧结果不等于本轮已通过。
<!-- AIOPS-HISTORY-NOTICE:END -->

# Rootless Docker实际验证记录

> [!tip] 现在学到哪一步才需要看这里
> `c4d08b4` 的 [离线修复演示](https://github.com/xiaoxiaoniu1/opsguard-agent/blob/c4d08b4026e45dc0c7dbb4833081fdb7666d7dbe/agent/demo.py) 在临时 Git 仓里运行 pytest，[健康检查用例](https://github.com/xiaoxiaoniu1/opsguard-agent/blob/c4d08b4026e45dc0c7dbb4833081fdb7666d7dbe/tests/test_remediation.py) 通过模拟命令回执和探针结果验证判断逻辑。这两项都能在本机完成。要验证容器是否真的启动、目标服务是否真的恢复，再查下面的环境记录。

实测：2026-10-21 14:02–14:07（Asia/Shanghai）。账户`xli`，主机`node1`。[[02-项目实战笔记/OpsGuard-Agent/03-服务器与复现条件|服务器与复现条件]] · [[02-项目实战笔记/OpsGuard-Agent/01-项目学习主线|完整学习主线]]

**2026-10-21 实测结论　当时 node1 账户下，标准Rootless路径未跑通容器。引擎可以启动，但容器创建和用户级systemd启动都被cgroup权限拦住；此前“具备主要前置条件”不能当作运行成功。** 本次未验证其他计算节点的Rootless运行能力，结果不泛化为整个集群都不可用。

## 实际结果

| 测试 | 结果 | 证据或含义 |
| --- | --- | --- |
| 用户命名空间 | 通过 | `unshare -Ur id`成功；显示的root仅属于新用户命名空间 |
| 工具与用户映射 | 通过 | Docker24.0.7、RootlessKit1.1.1、slirp4netns、newuidmap/newgidmap存在；subuid/subgid各65536映射 |
| 独立Rootless引擎 | 通过 | 使用独立socket与/data1数据目录启动，`docker info`返回`name=rootless`、overlay2、cgroupv2/systemd |
| Docker Hub下载 | 失败 | `busybox:1.36.1`下载访问registry-1.docker.io超时；约15秒返回错误，没有判断为镜像不存在 |
| 离线镜像导入 | 通过 | 用服务器自带静态`/usr/bin/busybox`构造最小rootfs并成功导入，排除镜像下载对容器启动测试的干扰 |
| 离线容器执行 | 失败 | `docker run --rm --network none ...`返回125；`unable to apply cgroup configuration`、`Interactive authentication required` |
| 用户级systemd启动 | 失败 | 临时用户服务配置Delegate后仍在启动前失败；日志为`Failed at step CGROUP`、`Permission denied`、`219/CGROUP` |
| Compose !override语义 | 失败 | 安装版本2.21.0；最小合并测试保留18080与18081两个端口，预期只保留18081；原项目使用该标签 |
| 容器间DNS、端口、卷、完整AIOps | 未运行 | 容器启动前置测试未通过；不能填为通过，也没有启动真实故障服务栈 |

第一次引擎直接启动成功后，实际运行容器才暴露cgroup问题。之后停止该引擎，尝试用户级临时systemd服务；第二条路径被拒绝后停止继续依赖测试。没有关闭cgroup、提升为特权容器或修改系统资源限制来制造“通过”。

## 关键错误

```text
容器创建：
unable to apply cgroup configuration
Interactive authentication required

用户级systemd服务：
Failed to attach to cgroup ...: Permission denied
Failed at step CGROUP spawning /usr/bin/dockerd-rootless.sh
status=219/CGROUP
```

这是实际启动路径的权限阻塞，与GPU显存是否足够是两个问题。用户命名空间和Rootless工具存在，只能证明前置条件的一部分。官方Rootless说明与限制见[Docker文档](https://docs.docker.com/engine/security/rootless/)和[故障排查](https://docs.docker.com/engine/security/rootless/troubleshoot/)。

Compose的`!override`要求2.24.4或更新版本，见[官方合并规则](https://docs.docker.com/reference/compose-file/merge/)。升级用户级Compose可以解决这项语义差异，但不会自动解决cgroup权限或镜像网络问题；本次没有安装升级。

## 测试位置与清理

服务器证据目录：

```text
/workspace/AIOPs/rootless-validation-20261021-140327/
  validation-report.json
  daemon.log
  systemd-journal.txt
  session.json
  session-systemd.json
  offline-image-tests.json
  systemd-tests.json
```

证据已同步到本机：`~/Documents/Codex/2026-09-29/nie-k/work/rootless-validation-20261021/`。

清理检查：第一次测试引擎已停止；临时用户服务已退出；按测试目录标识扫描剩余进程为0。保留日志、最小镜像缓存和测试目录用于复核。未修改系统Docker、用户组、sysctl、重启设置或原项目代码；未申请GPU、执行模型请求、训练或真实故障注入。

## 对学习和项目的影响

- 现有集群继续做核心代码、模拟验证、数据与奖励检查，以及已有轨迹上的SFT；多卡训练是否可运行另行实测。
- node1当前Rootless不能直接承担真实AIOps故障环境。若没有管理员支持，优先使用现有获准的Docker主机或能运行服务栈的个人电脑；没有这些资源时，再按需准备CPU故障环境。
- 原项目Agentic RL训练期间必须有在线工具环境；GPU模型和梯度更新可以留在集群，故障环境通过受控执行器连接。不是等GRPO全部结束后才接入真实环境。
- 镜像获取和Compose兼容也是部署前检查项；模拟工具或静态回放不记为原项目真实故障环境已复现。

本页记录的是环境实测结果，不代替学习者填写自己的理解、操作和训练成绩。
