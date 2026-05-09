#!/usr/bin/env python
"""Create RAG document folder structure."""

from pathlib import Path

base = Path('rag_sources')

folders = [
    # PCM Stream
    'PCM/Physics/11',
    'PCM/Physics/12',
    'PCM/Chemistry/11',
    'PCM/Chemistry/12',
    'PCM/Math/11',
    'PCM/Math/12',
    # BiPC Stream
    'BiPC/Biology/11',
    'BiPC/Biology/12',
    'BiPC/Physics/11',
    'BiPC/Physics/12',
    'BiPC/Chemistry/11',
    'BiPC/Chemistry/12',
    # PCMB Stream (NEET)
    'PCMB/Physics/11',
    'PCMB/Physics/12',
    'PCMB/Chemistry/11',
    'PCMB/Chemistry/12',
    'PCMB/Biology/11',
    'PCMB/Biology/12',
    'PCMB/Math/11',
    'PCMB/Math/12',
]

for folder in folders:
    path = base / folder
    path.mkdir(parents=True, exist_ok=True)
    print(f'✓ {folder}')

print('\n✅ RAG folder structure created successfully!')
print(f'\nBase directory: {base.resolve()}')
print('\nYou can now add:')
print('  - PDF files (*.pdf)')
print('  - Text files (*.txt)')
print('  - Markdown files (*.md)')
print('\nThen run: python scripts/ingest_rag.py --path PCM/Physics/11 --stream PCM --subject Physics --class-level 11')
