"""LLM Profiler エントリーポイント"""

import asyncio
import argparse
import sys

from src.runner.runner import Runner


def main():
    parser = argparse.ArgumentParser(description="LLM Profiler")
    subparsers = parser.add_subparsers(dest="command")

    # run-tp: TP層のみ測定
    tp_parser = subparsers.add_parser("run-tp", help="TP層のみ測定")
    tp_parser.add_argument("--config-dir", default="config/", help="設定ディレクトリ")

    # run-routing: ルーティングのみ実行
    routing_parser = subparsers.add_parser("run-routing", help="ルーティングのみ実行")
    routing_parser.add_argument(
        "--mp-set",
        default=None,
        help="使用するMPセット名。省略時はmp_sets.yamlのdefault_setを使用",
    )
    routing_parser.add_argument(
        "--domain", default="all", help="対象ドメイン。'all' で全ドメイン"
    )
    routing_parser.add_argument(
        "--task", default="all-tasks",
        help="対象タスク名。省略時は 'all-tasks'（全タスク + _all_in_one）",
    )
    routing_parser.add_argument(
        "--pipeline", action="store_true",
        help="パイプラインモード（フェーズ別に異なるモデルを推薦）",
    )
    routing_parser.add_argument(
        "--tp-run-id",
        default=None,
        help="使用するTP測定のrun_id。省略時は最新のTP結果",
    )
    routing_parser.add_argument("--config-dir", default="config/", help="設定ディレクトリ")

    # run: 全体実行（TP測定 + ルーティング）
    run_parser = subparsers.add_parser(
        "run", help="TP測定 + ルーティングを全体実行"
    )
    run_parser.add_argument("--mp-set", default=None, help="使用するMPセット名")
    run_parser.add_argument(
        "--domain", default="all", help="対象ドメイン。'all' で全ドメイン"
    )
    run_parser.add_argument("--config-dir", default="config/", help="設定ディレクトリ")

    # list-mp-sets: MPセット一覧
    list_parser = subparsers.add_parser(
        "list-mp-sets", help="定義済みMPセットの一覧表示"
    )
    list_parser.add_argument("--config-dir", default="config/", help="設定ディレクトリ")

    # check-mp: MPフィルタのドライラン
    check_parser = subparsers.add_parser("check-mp", help="MPフィルタのドライラン")
    check_parser.add_argument("--mp-set", required=True, help="MPセット名")
    check_parser.add_argument("--domain", required=True, help="対象ドメイン")
    check_parser.add_argument("--config-dir", default="config/", help="設定ディレクトリ")

    # update-mp-scores: MPスコアの自動更新
    update_mp_parser = subparsers.add_parser(
        "update-mp-scores", help="MPスコアの自動更新"
    )
    update_mp_parser.add_argument(
        "--source",
        default="huggingface",
        choices=["huggingface"],
        help="取得ソース",
    )
    update_mp_parser.add_argument(
        "--config-dir", default="config/", help="設定ディレクトリ"
    )

    # init-domain: ドメイン初期化（既存）
    init_parser = subparsers.add_parser(
        "init-domain", help="新ドメインの推奨プロファイルを生成"
    )
    init_parser.add_argument(
        "--name", required=True, help="ドメイン名（スネークケース）"
    )
    init_parser.add_argument(
        "--description", required=True, help="ドメインの説明文"
    )
    init_parser.add_argument("--config-dir", default="config/", help="設定ディレクトリ")

    # update-empirical: empirical更新（既存）
    update_parser = subparsers.add_parser(
        "update-empirical", help="実験結果からempirical更新"
    )
    update_parser.add_argument("--domain", required=True)
    update_parser.add_argument(
        "--results", required=True, help="実験結果ファイルパス"
    )
    update_parser.add_argument("--config-dir", default="config/", help="設定ディレクトリ")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    runner = Runner(config_dir=args.config_dir)

    if args.command == "run-tp":
        asyncio.run(runner.run_tp())
    elif args.command == "run-routing":
        asyncio.run(
            runner.run_routing(
                mp_set_name=args.mp_set,
                domain=args.domain,
                task=args.task,
                pipeline=args.pipeline,
                tp_run_id=args.tp_run_id,
            )
        )
    elif args.command == "run":
        asyncio.run(
            runner.run(
                mp_set_name=args.mp_set,
                domain=args.domain,
            )
        )
    elif args.command == "list-mp-sets":
        runner.run_list_mp_sets()
    elif args.command == "check-mp":
        runner.run_check_mp(mp_set_name=args.mp_set, domain=args.domain)
    elif args.command == "update-mp-scores":
        asyncio.run(runner.run_update_mp_scores(source=args.source))
    elif args.command == "init-domain":
        asyncio.run(runner.run_domain_init(args.name, args.description))
    elif args.command == "update-empirical":
        asyncio.run(runner.run_update_empirical(args.domain, args.results))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
