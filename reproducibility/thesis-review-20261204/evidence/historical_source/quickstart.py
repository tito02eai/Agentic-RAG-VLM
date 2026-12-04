#!/usr/bin/env python3
"""
Quick Start Script for Agentic RAG-VLM

This script helps you set up and test the Agentic RAG-VLM framework quickly.

Usage:
    python quickstart.py [--setup] [--demo] [--build-kb] [--check]
"""

import os
import sys
import subprocess
from pathlib import Path


def print_header(text):
    """Print formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70 + "\n")


def print_step(step_num, text):
    """Print step header."""
    print(f"\n[Step {step_num}] {text}")
    print("-" * 70)


def check_python_version():
    """Check Python version."""
    print_step(1, "Checking Python version")
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print("❌ Python 3.10+ is required!")
        return False
    
    print("✅ Python version is compatible")
    return True


def check_dependencies():
    """Check if required dependencies are installed."""
    print_step(2, "Checking dependencies")
    
    required_packages = [
        "torch",
        "transformers",
        "chromadb",
        "sentence_transformers",
        "PIL",
        "cv2",
        "yaml",
        "pydantic",
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package}")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("   Run: pip install -r robot_grasp_rag/requirements.txt")
        return False
    
    print("\n✅ All dependencies are installed")
    return True


def check_model_path():
    """Check if model path is configured."""
    print_step(3, "Checking model configuration")
    
    config_file = Path("robot_grasp_rag/config/config.yaml")
    if not config_file.exists():
        print("❌ Config file not found!")
        return False
    
    with open(config_file, 'r') as f:
        content = f.read()
    
    if 'model_path: ""' in content or "model_path: ''" in content:
        print("⚠️  Model path is not configured in config.yaml")
        print("\n   Please edit robot_grasp_rag/config/config.yaml and set:")
        print('   vlm.model_path: "/path/to/your/Qwen3-VL-8B"')
        print("\n   Download Qwen3-VL-8B from:")
        print("   https://huggingface.co/Qwen/Qwen3-VL-8B")
        return False
    
    print("✅ Model path is configured")
    return True


def setup_environment():
    """Setup the environment."""
    print_header("Setting up environment")
    
    if not check_python_version():
        return False
    
    if not check_dependencies():
        print("\n💡 Tip: Install dependencies with:")
        print("   pip install -r robot_grasp_rag/requirements.txt")
        return False
    
    if not check_model_path():
        return False
    
    print("\n✅ Environment setup complete!")
    return True


def build_knowledge_base():
    """Build the knowledge base."""
    print_header("Building Knowledge Base")
    
    script = Path("robot_grasp_rag/scripts/build_knowledge_base.py")
    if not script.exists():
        print("❌ Build script not found!")
        return False
    
    print("This will:")
    print("  - Create 116 grasp experiences")
    print("  - Generate sample images")
    print("  - Build ChromaDB vector index")
    print("\nRunning build script...\n")
    
    result = subprocess.run([
        sys.executable,
        str(script),
        "--output-dir", "./data",
        "--collection", "grasp_experiences",
    ])
    
    if result.returncode == 0:
        print("\n✅ Knowledge base built successfully!")
        return True
    else:
        print("\n❌ Failed to build knowledge base")
        return False


def run_demo():
    """Run demo."""
    print_header("Running Demo")
    
    test_image = Path("robot_grasp_rag/data/test_image.png")
    if not test_image.exists():
        print("❌ Test image not found!")
        return False
    
    script = Path("robot_grasp_rag/scripts/demo_grasp.py")
    if not script.exists():
        print("❌ Demo script not found!")
        return False
    
    print(f"Test image: {test_image}")
    print("\nRunning demo...\n")
    
    result = subprocess.run([
        sys.executable,
        str(script),
        "--image", str(test_image),
        "--query", "Pick up the red ceramic cup",
        "--verbose",
    ])
    
    if result.returncode == 0:
        print("\n✅ Demo completed successfully!")
        return True
    else:
        print("\n❌ Demo failed")
        return False


def check_installation():
    """Check complete installation."""
    print_header("Checking Installation")
    
    checks = {
        "Python version": check_python_version(),
        "Dependencies": check_dependencies(),
        "Model config": check_model_path(),
        "Knowledge base": Path("./data/chroma_db").exists(),
        "Test image": Path("robot_grasp_rag/data/test_image.png").exists(),
    }
    
    print("\nInstallation status:")
    for check, passed in checks.items():
        status = "✅" if passed else "❌"
        print(f"  {status} {check}")
    
    all_passed = all(checks.values())
    if all_passed:
        print("\n🎉 All checks passed! You're ready to use Agentic RAG-VLM!")
    else:
        print("\n⚠️  Some checks failed. Please fix the issues above.")
    
    return all_passed


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Quick start script for Agentic RAG-VLM"
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Setup environment and check dependencies",
    )
    parser.add_argument(
        "--build-kb",
        action="store_true",
        help="Build knowledge base",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check installation",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all steps (setup + build-kb + demo)",
    )
    
    args = parser.parse_args()
    
    # If no arguments, show help
    if not any([args.setup, args.build_kb, args.demo, args.check, args.all]):
        parser.print_help()
        return 0
    
    success = True
    
    try:
        if args.all or args.setup:
            if not setup_environment():
                success = False
        
        if args.all or args.build_kb:
            if not build_knowledge_base():
                success = False
        
        if args.all or args.demo:
            if not run_demo():
                success = False
        
        if args.check:
            if not check_installation():
                success = False
        
        if success:
            print_header("Success!")
            print("🎉 All operations completed successfully!")
            print("\nNext steps:")
            print("  1. Read README.md for detailed usage")
            print("  2. Run experiments: python run_full_experiments.py")
            print("  3. Check results: results/iros2026/")
        else:
            print_header("Completed with errors")
            print("⚠️  Some operations failed. Check the output above.")
        
        return 0 if success else 1
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
