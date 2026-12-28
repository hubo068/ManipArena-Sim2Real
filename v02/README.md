# Sim V0.2　新版仿真示范核验

[阶段报告](reports/Sim_V0.2.md) · [旧版与真机基线](reports/baseline02.md) · [版本配置](configs/v02.json)

新版固定至 [2bbd124d](https://huggingface.co/datasets/ManipArena/maniparena-dataset/tree/2bbd124d4554bccbf12a2ec115176cca09612c55/sim)。原数据保持只读。V0.2 不读取真机积木的验证或盲测文件。

## 公开索引和旧版基线

从仓库根按 [V0.1 说明](../README.md) 准备环境和核验后的本地输出，再进入 v02。新旧文件树默认通过官方公开 API 获取，可单独配置公开索引地址，不向该地址传送认证信息。下载脚本始终只向官方站点提供凭据。

```bash
cd v02
python -B src/official_index02.py
bash run02.sh manifest
bash run02.sh compare
bash run02.sh strata
bash run02.sh baseline --check
bash run02.sh profile --self-test
```

- `official_index02.py` 创建新版路径、字节数和 Git 对象编号清单。匿名文件请求只检查访问状态，不会保存示范内容。
- `manifest` 对照新旧文件树，`compare` 校验只读原始快照与训练范围的文件统计。另需主项目既有分区和归一化文件。
- `strata` 检查文件量随轨迹编号的变化。`baseline` 复核按整轨重采样的旧版估计。文件量不等于轨迹时长或视觉质量。

## 下载和内容检查

[数据集](https://huggingface.co/datasets/ManipArena/maniparena-dataset)需要授权。请使用已获准的账户。先运行 `hf auth login`，也可给下载命令加 `--prompt`，在终端隐藏输入只读令牌。不要在命令参数、日志或仓库内填写令牌。

```bash
bash run02.sh download --probe
bash run02.sh download
bash run02.sh download --check
bash run02.sh profile --check-only
bash run02.sh profile
bash run02.sh verify
bash run02.sh report
```

只允许固定版本下三个任务的 sim 文件，按 Git 普通对象或 LFS 指针检验内容，复用已通过校验的文件。缺文件时 `download --check` 会记录缺失并返回非零，须停止内容分析。需要在下载前复核公开索引时，可在检查缺失情况后单独运行 `verify`、`report`。这两项只复核清单和阶段报告，不声称已经下载数据。不要用 Python 优化模式关闭检查。

## 可选的 Windows 中转

如服务器直连不可用，可在本机 v02 下用 PowerShell 执行 `./acquire02.ps1 -Server <SSH别名> -Remote <远端绝对路径/v02>`。两端需先准备相同代码和公开清单，远端默认 Python 环境需包含依赖。SSH 主机密钥必须预先确认。使用 `-CheckSetup` 仅做本地清单检查，`-UseExistingLogin` 使用本机已有登录。上传只包含固定版本 sim 子目录，暂存区经完整性检查后通过硬链接接入，拒绝覆盖不同内容。完整受限下载与上传流程尚未实测。
