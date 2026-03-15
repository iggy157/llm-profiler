"""LLM Profiler エントリーポイント"""

import asyncio
import argparse
import sys

from src.runner.runner import Runner


def main():
    parser = argparse.ArgumentParser(description="LLM Profiler")
    subparsers = parser.add_subparsers(dest="command")

    # メイン実行
    run_parser = subparsers.add_parser(
        "run", help="プロファイリングとルーティングを実行"
    )
    run_parser.add_argument(
        "--config-dir", default="config/", help="設定ディレクトリ"
    )

    # ドメイン初期化
    init_parser = subparsers.add_parser(
        "init-domain", help="新ドメインの推奨プロファイルを生成"
    )
    init_parser.add_argument(
        "--name", required=True, help="ドメイン名（スネークケース）"
    )
    init_parser.add_argument(
        "--description", required=True, help="ドメインの説明文"
    )
    init_parser.add_argument(
        "--config-dir", default="config/", help="設定ディレクトリ"
    )

    # empirical更新
    update_parser = subparsers.add_parser(
        "update-empirical", help="実験結果からempirical更新"
    )
    update_parser.add_argument("--domain", required=True)
    update_parser.add_argument(
        "--results", required=True, help="実験結果ファイルパス"
    )
    update_parser.add_argument(
        "--config-dir", default="config/", help="設定ディレクトリ"
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    runner = Runner(config_dir=args.config_dir)

    if args.command == "run":
        asyncio.run(runner.run())
    elif args.command == "init-domain":
        asyncio.run(runner.run_domain_init(args.name, args.description))
    elif args.command == "update-empirical":
        asyncio.run(runner.run_update_empirical(args.domain, args.results))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
