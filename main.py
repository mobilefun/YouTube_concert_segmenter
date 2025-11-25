#!/usr/bin/env python3
"""
YouTube Song Segmenter

A tool to automatically detect and timestamp individual songs in YouTube videos
using OpenAI's Whisper for transcription and GPT-4 for intelligent analysis.

Usage:
    python main.py <youtube_url> [--api-key <key>] [--output <file>]

Example:
    python main.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
"""

import argparse
import os
import sys
from datetime import datetime
from song_segmenter import SongSegmenter

def main():
    parser = argparse.ArgumentParser(
        description="Automatically detect and timestamp songs in YouTube videos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
  python main.py "https://youtu.be/dQw4w9WgXcQ" --output my_playlist.txt
  python main.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ" --api-key sk-...

Environment Variables:
  OPENAI_API_KEY    Your OpenAI API key (alternative to --api-key)
        """
    )
    
    parser.add_argument(
        "youtube_url",
        help="YouTube video URL to analyze"
    )
    
    parser.add_argument(
        "--api-key",
        help="OpenAI API key (or set OPENAI_API_KEY environment variable)"
    )
    
    parser.add_argument(
        "--output", "-o",
        help="Output file for timestamps (default: auto-generated based on video title)"
    )
    
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Only output JSON format (no readable text)"
    )
    
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Don't export files, only print to console"
    )
    
    args = parser.parse_args()
    
    # Get API key
    api_key = args.api_key or os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("❌ Error: OpenAI API key required!")
        print("   Set OPENAI_API_KEY environment variable or use --api-key")
        sys.exit(1)
    
    # Validate URL
    if not ('youtube.com' in args.youtube_url or 'youtu.be' in args.youtube_url):
        print("❌ Error: Please provide a valid YouTube URL")
        sys.exit(1)
    
    try:
        # Initialize segmenter
        segmenter = SongSegmenter(api_key)
        
        # Process video
        print("🚀 Starting analysis...")
        result = segmenter.segment_video(args.youtube_url)
        
        if not result:
            print("❌ Failed to process video")
            sys.exit(1)
        
        # Print results
        if not args.json_only:
            segmenter.print_timestamps(result)
        
        # Export results
        if not args.no_export:
            if args.output:
                output_file = args.output
            else:
                # Generate filename from video title
                title = result['video_info']['title']
                safe_title = "".join(c for c in title if c.isalnum() or c in (' ', '-', '_')).rstrip()
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_file = f"{safe_title}_{timestamp}.txt"
            
            if args.json_only:
                # Only export JSON
                json_file = output_file.replace('.txt', '.json')
                import json
                with open(json_file, 'w', encoding='utf-8') as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                print(f"✅ Exported to: {json_file}")
            else:
                segmenter.export_timestamps(result, output_file)
        
        # Summary
        song_count = len(result.get('songs', []))
        duration = result['video_info']['duration']
        print(f"\n📊 SUMMARY:")
        print(f"   🎵 Songs detected: {song_count}")
        print(f"   ⏱️  Video duration: {segmenter._format_duration(duration)}")
        print(f"   📈 Average song length: {segmenter._format_duration(duration / song_count if song_count > 0 else 0)}")
        
        if song_count > 0:
            print("\n✅ Analysis complete! Song timestamps are ready.")
        else:
            print("\n⚠️  No songs detected. This might be:")
            print("   - A single long song")
            print("   - Instrumental music without clear boundaries")
            print("   - A video with no music content")
        
    except KeyboardInterrupt:
        print("\n⏹️  Analysis cancelled by user")
        sys.exit(0)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()