# CI 增量测试实现说明

MATE 使用 `.ci/test_sets.json` 作为提交前检查、PR CI 和 Daily CI 的统一测试影响映射。实现目标是在保证安全兜底的前提下，只运行受本次变更影响的算子测试，避免每个 PR 都执行全量 GPU 测试。


## 设计目标

- 算子局部变更只运行对应测试集。

- 公共实现变更运行所有反向依赖的测试集。

- 未映射文件、Git diff 获取失败等不确定情况自动回退全量。

- 只有 Markdown 文件或明确标记为 `skip` 的开发环境文件发生变化时，生成 `skip` plan，GPU job 启动后不执行 pytest。

- Daily CI 忽略增量映射，强制运行根目录全量测试。

- pre-commit、PR CI 和 Daily CI 共用一份映射，避免规则漂移。

## 实现组成

| 文件 | 作用 |
| --- | --- |
| `.ci/test_sets.json` | 定义测试集、preflight 和源码影响规则 |
| `scripts/ci_test_selector.py` | 校验映射、分析变更、生成 plan、执行测试 |
| `.pre-commit-config.yaml` | 提交前运行映射完整性检查 |
| `.ciConfig.yaml` | 定义唯一的 `jenkins/test_mate_ph1` GPU test job |

整体执行链路如下：

```text
Git changed paths
        |
        v
test checkout: ci_test_selector.py plan
        |
        +-- skip -----> GPU job 快速退出，不执行 pytest
        |
        +-- selected -> build -> 单个 mate GPU job -> 受影响测试
        |
        +-- full -----> build -> 单个 mate GPU job -> tests 全量
```

当前 `.ciConfig.yaml` 是静态 job 配置，因此 Markdown-only 和显式 `skip` 路径仍会创建 build 和 GPU pod，只能避免实际 pytest。若要同时省掉 build 和 GPU 调度资源，必须由 CI 平台在展开这些 job 之前运行 selector，并按 plan 的 `mode` 动态调度。

## 映射文件结构

`.ci/test_sets.json` 包含以下顶层字段：

```json
{
  "version": 1,
  "full_test_targets": ["tests"],
  "always_run": [],
  "test_sets": {},
  "rules": []
}
```

### test_sets

每个测试集描述一组一起运行的测试：

```json
{
  "msa": {
    "tests": [
      "tests/test_msa_fwd.py",
      "tests/test_msa_interface.py"
    ],
    "preflight_tests": [],
    "ci_job": "mate"
  }
}
```

字段含义：

- `tests`：该测试集的正式 pytest 文件。

- `preflight_tests`：正式测试前以 `MATE_DRY_RUN=1` 执行的 JIT 预编译测试。

- `ci_job`：执行该测试集的 CI lane。当前所有测试集统一使用 `mate`。

`full_test_targets` 当前为根目录 `tests`。Daily/full 模式直接运行该目标，因此即使新增测试文件时开发者绕过了 pre-commit，Daily 仍然可以发现它。

### rules

规则将源码路径映射到测试集：

```json
{
  "id": "msa",
  "patterns": [
    "mate/msa_interface.py",
    "mate/jit/msa_fwd.py",
    "mate/jit/msa_ops.py",
    "include/mate/attention/msa/**",
    "csrc/templates/attention/msa/**"
  ],
  "test_sets": ["msa"]
}
```

每条规则必须且只能定义一种动作：

- `test_sets`：选择指定测试集。

- `full: true`：强制执行全量测试。

- `skip: true`：明确声明该路径不需要 CI；只有命中 skip 规则的变更会生成 `skip` plan。

同一个路径可以命中多条规则，最终测试集取并集，不使用 first-match。例如 FMHA native header 同时被 FMHA、MSA 和 DeepGEMM 使用，对应规则会一次选择所有反向依赖测试。

Glob 规则采用路径组件语义：

- `*` 只匹配一个路径组件内的字符，不跨越 `/`。

- `**` 必须作为完整组件，匹配零个或多个路径组件。

- 路径统一转换为仓库相对 POSIX 格式并区分大小写。

构建系统、JIT runtime、测试基础设施、公共 native header 和选择器自身显式配置为 `full: true`。`test_sets.json` 本身使用独立的影响规则：生成 PR plan 时会比较 base/head 两份 manifest，并合并受影响测试集；只有 full 规则、全局测试目标等不安全变更才回退全量。

## 选择决策顺序

选择器按照以下顺序生成 plan：

1. Manifest 无法解析或结构非法：直接报错，禁止跳过测试。

2. 指定 `--full`、`MATE_CI_FORCE_FULL=1` 或 `MATE_CI_MODE=daily`：执行全量。

3. 无法获得 base revision、Git diff 执行失败或 changed-file 输入非法：安全回退全量。

4. 成功获得空 diff：返回 `skip/no_changes`。

5. 所有变更端点的后缀均为 `.md`，大小写不敏感：返回 `skip/markdown_only`。

6. Markdown 与代码混合变更：忽略 Markdown，只分析其他文件。

7. 对于包含 `test_sets.json` 的 Git diff，同时计算 base manifest 和当前 manifest 的影响结果并取测试集并集；manifest 中变更的 test set/rule 也会加入并集。

8. 任意路径命中 `full: true`：执行全量。

9. 任意非 Markdown 路径没有映射：执行全量，并记录 `unmapped_paths`。

10. 如果所有非 Markdown 路径都只命中 `skip: true` 规则，返回 `skip/ignored_paths`；它和测试集或 full 规则混合时，以后者为准。

11. 其余情况合并所有命中的测试集，返回 `selected`。

Git diff 使用 `--no-renames`，将 rename 视为一次删除和一次新增。这样旧路径和新路径都会参与判断，避免把 `old.py -> new.md` 错误识别为 Markdown-only。

典型结果如下：

| 变更 | 结果 |
| --- | --- |
| `README.md` | `skip`，不创建 CI job |
| 多个 `.md` 文件 | `skip`，不创建 CI job |
| `docker/**`、`internal/**`、开发容器配置 | `skip`，不执行 pytest |
| `README.md` + `mate/msa_interface.py` | `selected`，运行 MSA 测试 |
| 已映射源码 + 未映射 Python 文件 | `full` |
| `.md` + 未映射 `.rst` | `full` |
| `old.py -> new.md` | 同时检查两个端点，不按 Markdown-only 跳过 |

## Pre-commit 检查

`.pre-commit-config.yaml` 中的 `check-ci-test-map` hook 每次都会执行：

```yaml
- id: check-ci-test-map
  entry: python scripts/ci_test_selector.py pre-commit
  language: system
  pass_filenames: false
  always_run: true
```

该 hook 会检查：

- JSON 结构、版本、字段名称和规则 ID 是否有效。

- 所有测试文件和 preflight 文件是否存在。

- 根目录每个 `tests/test_*.py` 是否属于至少一个测试集。

- 所有 tracked 非 Markdown 文件是否至少命中一条规则。

- `.ciConfig.yaml`、manifest、selector、pre-commit 配置和 `tests/conftest.py` 是否强制映射到 full。

- staged diff 最终会选择哪些测试集。

如果新增非 Markdown 文件但没有配置映射，pre-commit 会失败并提示该文件在 CI 中将回退全量。hook 不会自动修改 JSON，因为程序无法可靠判断新文件属于哪个算子或公共层。

即使开发者使用 `--no-verify` 绕过本地 hook，PR CI 遇到未映射文件仍会执行全量。

## PR CI

test job 会 clone 对应提交，因此能够读取 Git diff。job 从 `tests/` 回到 MATE clone 根目录，在根目录生成 `ci-plan.json` 并立即消费；build 产物只负责提供 wheel，不传递测试选择元数据：

```bash
python scripts/ci_test_selector.py plan \
  --base origin/master \
  --head HEAD \
  --output ci-plan.json
```

plan 中包含：

- `mode` 和 `reason`。

- changed paths、命中的规则和未映射路径。

- 最终测试集、正式测试及 preflight 测试。

- 所需 CI job。

- manifest SHA-256。

未来若 CI 平台支持调度前 planning，调度器应按 mode 处理：

- `skip`：不调度 build 和 GPU test job。

- `selected`：执行 build，然后调度唯一的 `mate` test job。

- `full`：执行 build，然后用同一个 job 运行全量测试。

执行已有 plan：

```bash
python scripts/ci_test_selector.py run \
  --plan ci-plan.json \
  --ci-job mate
```

runner 会验证 plan 中的 manifest hash 和派生执行字段，避免使用旧映射生成的 plan，也避免通过篡改 plan 注入额外 pytest 参数。

test 阶段也可以使用以下环境变量替代显式 Git refs：

- `MATE_CI_CHANGED_FILES`：换行分隔路径或 JSON 字符串数组。

- `MATE_CI_BASE_SHA` 和可选的 `MATE_CI_HEAD_SHA`。

- Jenkins `CHANGE_TARGET`，选择器会尝试解析 `origin/$CHANGE_TARGET`。

- `MATE_CI_FORCE_FULL=1` 或 `MATE_CI_MODE=daily`。

缺少有效输入时不会猜测影响范围，而是生成 full plan。当前 CI 显式比较 `origin/master...HEAD`，不依赖 build 包携带 diff 或 plan。

## 单 GPU Job 与 FMHA

`.ciConfig.yaml` 当前只定义一个 `jenkins/test_mate_ph1`：

```yaml
compileCmd: "python -m build --wheel --no-isolation"
runCmd: "cd .. && python scripts/ci_test_selector.py plan --base origin/master --head HEAD --output ci-plan.json && python scripts/ci_test_selector.py run --plan ci-plan.json --ci-job mate"
```

旧的 `others/fmha` 两个静态 job 和 pytest file shard 已删除。FMHA 现在与其他算子一样，只在映射命中或 full/Daily 模式下运行，不再额外创建 FMHA 专用 GPU job。

单 job 保留原 FMHA job 的 64 CPU / 500 GiB 资源配置，确保 FMHA 被选中时具有足够的 JIT 编译资源。代价是非 FMHA 变更也使用同一资源规格；如果 CI 平台后续支持根据 plan 动态设置资源，可以进一步按测试集选择资源 profile。

FMHA、FMHA backward 和 SparseMLA 当前保留 `preflight_tests`。它们通过 FakeTensor 和 `MATE_DRY_RUN=1` 并行完成 JIT 预编译及 cache warmup，不是第二个 GPU correctness job。正式测试仍只在同一个 `mate` job 中执行一次。

选择器会将 `MATE_PYTEST_SHARD_TOTAL` 固定为 `1`，因为测试文件已经由 plan 选定，不再需要 `tests/conftest.py` 二次分片。

## Daily CI

Daily CI 强制生成 full plan：

```bash
python scripts/ci_test_selector.py plan \
  --full \
  --reason daily \
  --output ci-plan.json
```

也可以在现有 job 中设置：

```bash
export MATE_CI_MODE=daily
```

full/Daily 模式运行 `full_test_targets` 中的根目录 `tests`，当前覆盖 21 个 `tests/test_*.py` 文件。Daily 不依赖本次 changed paths，用于发现影响映射遗漏和跨算子回归。

## 增加或修改算子映射

新增算子时按以下步骤操作：

1. 在 `test_sets` 中增加测试集，并列出正式测试文件。

2. 如需 JIT 预编译，在 `preflight_tests` 中列出测试文件。

3. 为 Python、TileLang、Jinja 模板、native header、benchmark 和 wrapper 增加路径规则。

4. 检查公共代码的所有反向依赖，并将对应测试集全部加入规则。

5. 全局构建、JIT runtime 或测试设施变更使用 `full: true`。

6. 运行映射校验和完整 pre-commit。

```bash
python scripts/ci_test_selector.py validate
pre-commit run -a
```

可以使用 `explain` 快速检查某个路径会触发哪些测试：

```bash
python scripts/ci_test_selector.py explain \
  include/mate/attention/fmha/utils.hpp
```

## 安全和故障兜底

- Manifest 采用严格 JSON，拒绝重复 key、未知字段、非法路径和不存在的测试集。

- runner 使用参数数组调用 subprocess，不通过 `shell=True` 拼接测试路径。

- plan 保存 manifest hash，并在执行前重新验证测试集和派生字段。

- 未映射路径、diff 失败和 base revision 缺失均回退全量。

- selector、`.ciConfig.yaml` 和测试基础设施自身变更触发 full；manifest 变更优先使用 base/head 测试集并集，无法安全比较时才回退 full。

- 对不可信 PR，应在可信 target revision 中运行调度侧 selector，或在 PR checkout 外验证 manifest。PR 自己提供的 selector 不能作为安全边界。

## 当前验证状态

当前实现包含 18 个测试集和 59 条影响规则，Daily/full 覆盖 21 个根测试文件。选择器通过映射校验和 CI 运行路径本身验证；规则覆盖 Markdown-only、显式 skip、混合变更、未映射回退、规则合并、rename/delete、plan 防篡改和 runner shard 行为。

提交前应至少确认：

```bash
python -m json.tool .ci/test_sets.json >/dev/null
python scripts/ci_test_selector.py validate
pre-commit run -a
```

当前 `full_test_targets` 只包含根目录 `tests`。`wrappers/**` 的源码变更会映射到对应核心算子测试，但 wrapper 子项目自己的 pytest 尚未纳入 Daily full；如需覆盖，应将 wrapper 测试安装和执行方式增加为独立测试集。
