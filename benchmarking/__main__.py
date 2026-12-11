import argparse
from pathlib import Path
import webbrowser

from .data import prepare, write_json
from .evaluate import evaluate, render_results
from .review import create_server


def main():
    parser = argparse.ArgumentParser(description='Prepare, review, and score basketball clip labels.')
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('prepare', help='Freeze existing analysis traces without inventing labels.')
    build.add_argument('--folder', required=True)
    build.add_argument('--trace', action='append', required=True)
    build.add_argument('--game-id', action='append', required=True)
    build.add_argument('--split', choices=('development', 'test'), default='development')
    build.add_argument('--test-game', action='append', default=[],
                       help='Put every clip of this game in test; remaining games are development.')
    review = commands.add_parser('review', help='Open the local frame annotation screen.')
    review.add_argument('--manifest', default='benchmarks/pilot/manifest.json')
    review.add_argument('--port', type=int, default=8765)
    review.add_argument('--open', action='store_true')
    score = commands.add_parser('evaluate', help='Compare all methods using reviewed annotations.')
    score.add_argument('--manifest', default='benchmarks/pilot/manifest.json')
    score.add_argument('--split', choices=('development', 'test'), default='development')
    score.add_argument('--allow-draft', action='store_true')
    score.add_argument('--output', default='output_videos/benchmark_results.json')
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            print(prepare(args.folder, args.trace, args.game_id, args.split, args.test_game))
        elif args.command == 'review':
            server = create_server(args.manifest, args.port)
            url = f'http://127.0.0.1:{server.server_port}/'
            print(f'Review screen: {url}', flush=True)
            if args.open:
                webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
        else:
            result = evaluate(args.manifest, args.split, args.allow_draft)
            write_json(args.output, result)
            Path(args.output).with_suffix('.md').write_text(render_results(result), encoding='utf-8')
            print(f"{result['status']}: {result['clip_count']} {args.split} clips. {Path(args.output).resolve()}")
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(2, f'Benchmark error: {error}\n')


if __name__ == '__main__':
    main()
