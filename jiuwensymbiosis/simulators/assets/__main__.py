"""显式资产库操作：python -m jiuwensymbiosis.simulators.assets --help。"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path
from typing import Any

if not __package__:
    from runpy import run_path

    globals().update(run_path(str(Path(__file__).resolve().parents[1] / "_standalone.py"))["entry_context"](__file__))

from . import AssetError, AssetLibrary, build_index, generated, initialize_config, probe_asset
from .catalog import ASSET_ITEMS, PROFILES, git_robot_ids
from .preflight import check_catalog_environment
from .profiles import (
    import_local_asset,
    inspect_profiles,
    install_item,
    install_profile,
)
from .robot_assets import complete_policies, fetch_assets, register_robot, simulator_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="本仓库的本地资产目录：通用目录树 / GenieSim / SpiritAI / 双 Profile")
    parser.add_argument("--config", help="build / init-config 的 YAML；默认仿真数据根下 configs/simulators/assets.yaml")
    parser.add_argument("--index", help="查询使用的 SQLite；默认仿真数据根下 outputs/simulator-assets/index.sqlite")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init-config", help="生成本机资产配置示例，不覆盖已有文件")
    commands.add_parser("build", help="扫描并原子替换索引；不修改源资产")
    commands.add_parser("status", help="构建摘要、诊断及验证边界")
    doctor = commands.add_parser("doctor", help="检查当前机器与 Python 环境对各仿真 Profile 的就绪状态")
    doctor.add_argument("--home", type=Path, default=simulator_root(), help="本机仿真数据根")
    profiles_cmd = commands.add_parser("profiles", help="查看仿真 Profile 清单与本机安装状态")
    profiles_cmd.add_argument("--home", type=Path, default=simulator_root(), help="本机仿真数据根")

    install_prof = commands.add_parser("install-profile", help="按 Profile 下载、校验并登记官方开源仿真资产")
    install_prof.add_argument("profile", choices=tuple(PROFILES))
    install_prof.add_argument(
        "--storage-dir", type=Path, help="资产下载存储目录；默认 ~/.jiuwensymbiosis/simulators/assets"
    )
    install_prof.add_argument("--replace", action="store_true", help="允许更改已登记资产的路径")
    install_prof.add_argument("--home", type=Path, default=simulator_root(), help="本机仿真数据根")
    install_prof.add_argument(
        "--include-optional", action="store_true", help="同时下载该 Profile 的备选在线资产（如 InteriorAgent）"
    )

    install_one = commands.add_parser("install-item", help="下载、校验并登记单个官方开源仿真资产")
    install_one.add_argument(
        "item",
        choices=tuple(k for k, v in ASSET_ITEMS.items() if v.source_type != "local_import"),
    )
    install_one.add_argument("--storage-dir", type=Path, help="资产下载存储目录")
    install_one.add_argument("--replace", action="store_true", help="允许更改已登记资产的路径")
    install_one.add_argument("--home", type=Path, default=simulator_root(), help="本机仿真数据根")

    import_cmd = commands.add_parser("import-local", help="校验并登记已有本地资产目录（如 MOZ1 / InteriorAgent）")
    import_cmd.add_argument("item", choices=tuple(ASSET_ITEMS))
    import_cmd.add_argument("--source", type=Path, required=True, help="已有本地资产目录")
    import_cmd.add_argument("--home", type=Path, default=simulator_root(), help="本机仿真数据根")
    import_cmd.add_argument("--replace", action="store_true", help="若同 ID 根已指向其他路径，允许显式替换")

    scene = commands.add_parser("register-scene", help="校验并登记独立的本地 USD 场景包")
    scene.add_argument("--source", type=Path, required=True)
    scene.add_argument("--entry", required=True, help="包内的相对 USD 路径")
    scene.add_argument("--title", required=True)

    register = commands.add_parser("register-robot", help="登记外置机器人；--fetch 显式下载固定官方版本")
    register.add_argument("robot", choices=git_robot_ids())
    register.add_argument("--source", type=Path, help="已有 checkout 或新下载目录；默认数据根下 outputs/vendor/<robot>")
    register.add_argument("--home", type=Path, default=simulator_root(), help="本机仿真数据根，不覆盖已有资产根")
    download = register.add_mutually_exclusive_group()
    download.add_argument("--fetch", action="store_true", help="下载并校验官方资产；目标目录必须尚不存在")
    download.add_argument("--complete", action="store_true", help="给已有官方模型补齐缺失的固定版本策略并重建索引")
    search = commands.add_parser("search", help="分页查询文件级候选")
    search.add_argument("query", nargs="?", default="")
    for name in ("root-id", "kind", "category", "preview-mode"):
        search.add_argument("--" + name)
    search.add_argument("--limit", type=int, default=30)
    search.add_argument("--offset", type=int, default=0)
    show = commands.add_parser("show", help="按 ID 查询并重新检查入口文件")
    show.add_argument("id")
    probe = commands.add_parser("probe", help="检查 URDF 引用与材质；可选 USD 元数据和引用探测")
    probe.add_argument("id")
    probe.add_argument("--usd", action="store_true")
    args = parser.parse_args(argv)
    home_commands = {"register-robot", "profiles", "install-profile", "install-item", "import-local", "doctor"}
    if args.command == "register-scene" and (args.config or args.index):
        parser.error("register-scene 使用 JIUWENSYMBIOSIS_SIMULATOR_HOME 指定的数据根")
    if args.command in home_commands and (args.config or args.index):
        parser.error(f"{args.command} 使用 --home 指定仿真数据根；不接受 --config 或 --index")
    if args.command not in {"build", "init-config", *home_commands} and args.config:
        parser.error("查询不读取 YAML；请用 --index 指定 SQLite")
    if args.command in {"build", "init-config"} and args.index:
        parser.error("build 的索引输出位置由 YAML 的 index 指定")
    try:
        result: dict[str, Any]
        library = AssetLibrary(args.index)
        if args.command == "init-config":
            result = {"config": str(initialize_config(args.config)), "next_step": "编辑 roots[].path 后运行 build"}
        elif args.command == "doctor":
            result = check_catalog_environment(inspect_profiles(home=args.home)["profiles"]).to_dict()
        elif args.command == "profiles":
            result = inspect_profiles(home=args.home)
        elif args.command == "install-profile":
            result = install_profile(
                args.profile,
                storage_dir=args.storage_dir,
                replace_existing=args.replace,
                home=args.home,
                include_optional=args.include_optional,
            )
        elif args.command == "install-item":
            result = install_item(
                args.item,
                storage_dir=args.storage_dir,
                replace_existing=args.replace,
                home=args.home,
            )
        elif args.command == "import-local":
            result = import_local_asset(
                args.item,
                args.source,
                home=args.home,
                replace_existing=args.replace,
            )
        elif args.command == "register-scene":
            result = {"scene_id": generated.register_scene(args.source, args.entry, args.title)}
        elif args.command == "register-robot":
            folder = ASSET_ITEMS[args.robot].default_folder
            source = args.source or args.home / "outputs/vendor" / folder
            if args.fetch:
                fetch_assets(args.robot, source)
            if args.complete:
                complete_policies(args.robot, source)
            result = register_robot(args.robot, source, args.home)
        elif args.command == "build":
            result = build_index(args.config)
        elif args.command == "status":
            result = library.status()
        elif args.command == "search":
            result = asdict(
                library.search(
                    **{
                        key: getattr(args, key)
                        for key in ("query", "root_id", "kind", "category", "preview_mode", "limit", "offset")
                    }
                )
            )
        elif args.command == "show":
            resolved = generated.resolve(args.id) if args.id.startswith(generated.PREFIX) else library.resolve(args.id)
            result = {**resolved.asset.to_dict(), "paths": {role: str(path) for role, path in resolved.paths.items()}}
        else:
            result = probe_asset(library, args.id, usd=args.usd)
    except (AssetError, OSError, ET.ParseError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
        # These streams carry the CLI JSON protocol, not prefixed log messages.
        json.dump({"error": str(exc)}, sys.stderr, ensure_ascii=False)
        return 1
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
