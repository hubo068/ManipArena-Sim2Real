# Sim V0.2　新版仿真示范核验

[实验报告](reports/Sim_V0.2.md) · [旧版与真机基线](reports/baseline02.md) · [版本配置](configs/v02.json)

[逐任务三域对照](reports/tables02.md) · [整轨重采样区间](reports/intervals02.md)

新版固定至 [2bbd124d](https://huggingface.co/datasets/ManipArena/maniparena-dataset/tree/2bbd124d4554bccbf12a2ec115176cca09612c55/sim)。本轮 1,662 条示范的 6,660 个文件均已核验，合计 8,548,678,463 字节。原数据保持只读。V0.2 不读取真机积木的验证或盲测文件。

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
```

只允许固定版本下三个任务的 sim 文件，按 Git 普通对象或 LFS 指针检验内容，复用已通过校验的文件。缺文件时 `download --check` 会记录缺失并返回非零，须停止内容分析。完成内容分析并生成两份汇总表后再渲染完整报告。不要用 Python 优化模式关闭检查。

## 可选的 Windows 中转

如服务器直连不可用，可在本机 v02 下用 PowerShell 执行 `./acquire02.ps1 -Server <SSH别名> -Remote <远端绝对路径/v02>`。两端需先准备相同代码和公开清单，远端默认 Python 环境需包含依赖。SSH 主机密钥必须预先确认。使用 `-CheckSetup` 仅做本地清单检查，`-UseExistingLogin` 使用本机已有登录。上传只包含固定版本 sim 子目录，暂存区经完整性检查后通过硬链接接入，拒绝覆盖不同内容。本次通过 Windows 中转完成全部文件的下载、上传和接收端校验。

## Hugging Face 只读授权

1. 使用个人账号登录 [ManipArena 数据集页](https://huggingface.co/datasets/ManipArena/maniparena-dataset)，阅读条款并按要求提交资料。数据集页面说明会自动批准。已获访问权限的账号可跳过此步。
2. 使用同一账号打开[限定数据集的令牌创建页](https://huggingface.co/settings/tokens/new?tokenType=fineGrained&displayName=ManipArena-Sim02&repos=dataset%3AManipArena%2Fmaniparena-dataset&repoPermissions=repo.content.read)，在创建前检查已选中该数据集，且只有读取文件内容的权限。预填范围由 [Hugging Face 令牌文档](https://huggingface.co/docs/hub/security-tokens) 定义。令牌权限不能替代账号授权。
3. Windows 中转脚本加 `-Dialog`，在本机输入框粘贴只读令牌。下载器也支持 `--dialog` 和交互终端 `--prompt`。不要把令牌写进命令、聊天或代码。令牌只发给官方站点，重定向到其他主机时不携带它。中转只上传通过检查的仿真文件。完成后可从个人设置撤销临时令牌。
4. 出现 401 或 403 时停止并检查账号权限和令牌范围。重新运行会复核已完成文件。上传前若校验失败，不会启动远端分析。已下载并复查完整时可用 `-UploadOnly` 重试上传。

## 确认下载是否开始

启动正式下载时，下载器在本机写入 `data/transfer_status.json`。记录仅含时间、版本、阶段、错误类别、已验证文件数和字节数。已验证文件数包含元数据及复用的文件。状态仅代表最近一次运行，判断中断时须同时检查进程和记录时间。

| 阶段 | 含义 |
|---|---|
| `waiting` | 正在等待本机输入或查找已有登录 |
| `checking` | 检查空间和三个任务的元数据 |
| `downloading` | 通过初检，继续传输与核验 |
| `stopped` | 下载中止，查看 `code`，不要分享令牌或签名链接 |
| `complete` | 下载器已验证本地清单，仍须在接收端独立核验 |

遇到 `missing_login` 或 `invalid_format`，先检查隐藏输入是否成功。遇到 `HTTP_401` 或 `HTTP_403`，核对令牌是否有效、所属账号是否已获准访问，以及读取权限是否覆盖目标数据集。遇到 `incomplete`，可查看本机 `data/transfer.json` 中的分类计数。不要从文件计数推断完成轨迹数。

## 复核和生成对照表

在 `v02/` 运行以下命令。前三项只使用合成输入。最后三项需要全部文件已经核验，且完成 `compare`、`profile`、`verify`。只生成汇总表，不能代替核对实验结论。

```bash
python -B -m unittest discover -s tests -p 'test_download02.py'
bash run02.sh tables --self-test
bash run02.sh intervals --self-test
bash run02.sh tables --check-only
bash run02.sh tables --write
bash run02.sh intervals --write
```

### 元数据、数值表和相机核验

完成上述步骤后执行以下命令。分析结果保存到本地 `data/`，HTML 报告保存到 `reports/`。

```bash
bash run02.sh metadata
bash run02.sh numeric
bash run02.sh groups
bash run02.sh overlap
bash run02.sh aspect
bash run02.sh report --check-only
bash run02.sh report
```

- `metadata` 独立校验 12 个元数据文件，比较按文件量和按时长选择的分段点，复核统计向量的实际宽度及按钮指令构成。
- `numeric` 解析所有 1,662 个表，复算前 14 列统计量、时间网格、标签移位、夹爪重复列、运动步幅及五步时钟偏差，检查跨版本整轨重合。
- `groups` 在同一编号切点两侧复查时长、路程和运动幅度，并按色序名称对齐新旧按钮指令。可以与 `numeric` 一样使用 `--from-bundle` 预先核查数值表。
- `aspect` 按训练白名单复用前视相机抽样，比较固定缩放和等比缩放。该步骤需要原有训练数据和分区，重算结果必须复现既有基线。用 `--self-test` 可先用合成输入测试。

视频仍在下载时可以先独立核对数值。仅当全部元数据和轨迹表已到齐，才可在中转端运行 `python -B src/numeric02.py --pack` 生成 `cache/sim_tables02.zip`，再把此受限临时文件传至计算端同名位置。计算端运行 `bash run02.sh numeric --from-bundle`，逐项验证后在内存中读取，生成 `data/numeric_preview02.json`。默认全量运行会重新读取原文件并逐项比较两次结果。该临时文件不进入仓库。

### 排除重新封装与编号变化的影响

`bash run02.sh overlap --old-only` 仅核对旧版仿真轨迹内容。完成上述全量核验后用 `bash run02.sh overlap` 比较新旧版末端状态、全状态以及状态与动作的整轨摘要。脚本对输入表重新验证文件对象，按任务跨编号匹配，结果存入 `data/overlap02.json`。这项比较不检测近似重复。

### 渲染报告

正文已链接两份附录，`bash run02.sh report --check-only` 会重算附录、校验图表和链接。检查通过后运行 `bash run02.sh report` 生成 HTML。输入缺失或检查失败时停止，已有 HTML 不代表本次重算结果。

`reports/tables02.md` 对照各任务的时长、动作时序、夹爪、相机和按钮指令构成。缺文件、版本错误或历史参照不匹配时停止。

`reports/intervals02.md` 给出整轨重采样的时长和图像差值区间、编号分段与三路视频显示时间戳核查。新版视频逐个检查显示时间戳，解码图像统计每个任务仅用固定抽样的 24 条示范。
