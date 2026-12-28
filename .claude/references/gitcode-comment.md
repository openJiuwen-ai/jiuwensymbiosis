# GitCode PR 回帖操作

仅在用户明确授权向目标 PR 发布意见、准备执行回帖时使用。仅检视、复审、
只读分析、准备草稿或编辑 skill 都不授权外发。已有授权不重复询问。

## 1. 确认目标和草稿

- 按 [GitCode PR 检视流程](../skills/gitcode-pr-review/SKILL.md)第 7 节核对仓库、
  PR 状态和目标分支。开放 PR 重新核对 target、head SHA，历史回顾核对合入提交。
  版本变化时按该流程第 6 节复核并更新草稿。持续变动或无法确认版本时保留草稿，
  暂不发布。
- 默认用一条 Markdown 评论按该流程第 5 节交付架构和代码两类结论。仅在用户
  要求时分开发表，各条标明同一组冻结版本。

## 2. API 与凭据

GitCode 使用 Gitee 风格的 v5 API。公开信息可匿名读取，写入需要 API 令牌。
将 `{owner}`、`{repo}` 和 `{n}` 替换为核对过的仓库所有者、仓库名和 PR 编号。

| 操作 | 方法 | 端点 |
| --- | --- | --- |
| 核对 PR 元数据 | `GET` | `https://gitcode.com/api/v5/repos/{owner}/{repo}/pulls/{n}` |
| 读取评论列表 | `GET` | `https://gitcode.com/api/v5/repos/{owner}/{repo}/pulls/{n}/comments` |
| 发布评论 | `POST` | `https://gitcode.com/api/v5/repos/{owner}/{repo}/pulls/{n}/comments` |

- **默认到发布时才获取凭据**。先完成两类检视、文档同步及三方件检查和完整评论草稿，
  再检查发布进程是否已有非空的 `GITCODE_TOKEN`。若没有，读取用户指定的
  `GITCODE_TOKEN_FILE` 所指的个人访问令牌文件。两者都没有时，才请用户配置
  环境变量或提供本地令牌文件路径，不要求把令牌贴进对话。
  仅当读取 PR 本身需要认证时，提前获取读取所需的凭据并说明原因。只读或
  仅修改 skill 时不为回帖索取凭据。
- **SSH 私钥不能代替 API 令牌**。文件须由用户管理并仅当前用户可读，不扫描
  家目录或猜测密钥路径。使用发布评论所需的最小权限。遇到 401/403 时核对
  令牌有效性及仓库／评论权限，不自动申请或扩大权限。
- 只在发送请求的进程内读取令牌并构造认证头。不把值写入临时文件、源码、
  评论、命令行参数、URL、日志或工具输出。不要用 `cat` 显示令牌文件，
  不使用 shell 展开认证头或开启请求调试。允许去掉文件末尾换行，拒绝空值
  及内部空白／控制字符。请求不跟随重定向，不能把认证头转发到其他地址。
- 发布后不复制、删除或修改用户提供的令牌文件，也不默认要求吊销已有令牌。
  临时令牌的撤销按用户约定处理。保留评论 Markdown 草稿供修正轮引用。

## 3. 发布评论

- 正文是 Markdown，JSON 编码和认证均在进程内完成。下例仅在用户已授权回帖、
  目标仓库／PR 已核对且凭据已就绪时执行。替换目标和草稿路径，不填入令牌值。

  ```bash
  python3 - <<'PY'
  import json
  import os
  from pathlib import Path
  from urllib.error import HTTPError, URLError
  from urllib.request import HTTPRedirectHandler, Request, build_opener

  class NoRedirect(HTTPRedirectHandler):
      def redirect_request(self, req, fp, code, msg, headers, newurl):
          return None

  token = os.environ.get("GITCODE_TOKEN", "")
  if not token:
      token_file = os.environ.get("GITCODE_TOKEN_FILE")
      if not token_file:
          raise SystemExit("缺少发布凭据；请配置环境变量或提供本地令牌文件路径。")
      try:
          token_path = Path(token_file).expanduser()
          if token_path.stat().st_mode & 0o077:
              raise SystemExit("令牌文件须仅当前用户可读。")
          token = token_path.read_text(encoding="utf-8")
      except (OSError, UnicodeError):
          raise SystemExit("无法读取令牌文件。") from None
  token = token.rstrip("\r\n")
  if not token or any(ord(c) <= 32 or ord(c) >= 127 for c in token):
      raise SystemExit("令牌为空或格式无效。")

  url = "https://gitcode.com/api/v5/repos/<owner>/<repo>/pulls/<n>/comments"
  body = Path("/tmp/pr<N>-review-comment.md").read_text(encoding="utf-8")
  request = Request(
      url,
      data=json.dumps({"body": body}).encode("utf-8"),
      headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
      method="POST",
  )
  try:
      with build_opener(NoRedirect()).open(request, timeout=30) as response:
          status = response.status
  except HTTPError as error:
      raise SystemExit(f"回帖返回 HTTP {error.code}；先检查评论列表再决定是否重试。") from None
  except (URLError, OSError):
      raise SystemExit("回帖网络异常，结果待核实；先回读评论，避免重复发布。") from None
  if status != 201:
      raise SystemExit(f"收到 HTTP {status}，尚未确认发布成功；请回读评论。")
  print("HTTP 201；仍须回读并核对评论。")
  PY
  ```

## 4. 回读核对与失败处理

- 收到 HTTP **201** 后，使用相同的凭据读取方式执行 `GET .../comments`。
  核对评论作者与发布账号一致，正文和冻结版本与草稿一致。分开发表时逐条核对，
  确认架构、代码、文档同步和三方件结论未遗漏。
  响应体字段可能与 Gitee 不完全一致（如缺 `html_url`），以回读为准。
- 超时、断连或返回非预期状态时，先回读评论核实发布结果，未确认前不自动重复 POST。
- 缺少凭据、API 失败、回读不一致或发布受阻时，保留草稿并说明发布状态和
  未确认事项。静态检视结论不变，未核实前不声称已成功回帖。
