
## 如何用Linux查日志

如何看错误日志排查问题？ grep 'ERROR' XX.log --color -A10 查找含ERROR的部分，每部分都输出后10行，可以完整看清错误堆栈，且ERROR标红，方便发现。 如何实时查看错误日志呢？ tail -f -n 300 XX.log | grep 'ERROR' --color -A10 循环查找具有ERROR的日志，查找文件后300行，且把ERROR部分标红，每部分都输出后10行，可以实时更新日志，很适合代码发版的时候使用，及时发现错误。 如何查看指定时间区间的日志？ grep '2026-05-20 09:1[0-9]' test.log -A10 查看九点十分到九点二十的日志，时间格式根据日志内容选择。 如何记录打点？ grep 'test this data' XX.log | wc -l 记录test this data出现的行数，一般可以用于用记录代码里的打点

