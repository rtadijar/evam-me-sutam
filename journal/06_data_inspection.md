# Data Inspection Implementation

**Date**: 2025-07-31

## Overview

The inspection module (`src/inspection/`) provides comprehensive tools for analyzing and visualizing the project's data at each stage of the pipeline. This helps monitor data quality and identify potential issues.

## Key Components

### DataInspector Class

Located in `src/inspection/data_inspector.py`, this class generates reports and visualizations.

#### Core Methods:

1. **`inspect_scraped_talks(talks_json)`**:
   - Analyzes talk metadata
   - Date ranges and yearly distribution
   - Scraping success rates

2. **`inspect_alignments(alignment_dir)`**:
   - Alignment quality scores
   - Audio duration statistics
   - Chunk distribution

3. **`inspect_term_index(term_index_path)`**:
   - Term category breakdown
   - Frequency analysis
   - Top terms by category

4. **`inspect_filtered_chunks(chunks_file)`**:
   - Term density distribution
   - Alignment quality metrics
   - Retention rates

5. **`generate_report(output_path)`**:
   - Comprehensive markdown report
   - All statistics and visualizations

## Visualizations

Generated plots include:

1. **Talks by Year**: Bar chart showing temporal distribution
2. **Scraping Status**: Pie chart of success/failure rates
3. **Alignment Scores**: Histogram with mean indicator
4. **Term Categories**: Bar chart of Pali/Thai/technical terms
5. **Top Terms**: Horizontal bar chart of most frequent terms
6. **Term Density**: Distribution of terms per chunk

## Report Format

The inspection report includes:
```markdown
# Wat Metta Transcription Project - Data Inspection Report

## Scraped Talks
- Total talks: 87
- Date range: 2011-01-01 to 2025-07-12

### Talks by Year
| Year | Count |
|------|-------|
| 2025 | 15    |
| 2024 | 45    |
...

## Term Analysis
- Total unique terms: 856

### Top 10 Terms
| Term      | Frequency |
|-----------|-----------|
| dhamma    | 245       |
| buddha    | 189       |
...
```

## Statistics Tracked

### Scraping Statistics
- Total talks with transcripts
- Temporal distribution
- Success/failure rates
- Date ranges

### Alignment Statistics
- Mean alignment score (target: >0.8)
- Total audio hours
- Chunks per talk
- Duration distribution

### Term Statistics
- Unique term count
- Category distribution
- Frequency rankings
- Coverage metrics

### Filtering Statistics
- Chunk retention rate
- Term density distribution
- Quality score distribution

## Usage

```bash
# Generate full report
uv run python src/inspection/inspect_data.py

# Inspect specific component
uv run python src/inspection/inspect_data.py --component terms

# Custom output path
uv run python src/inspection/inspect_data.py \
    --output reports/inspection_$(date +%Y%m%d).md
```

## Design Decisions

1. **Modular Inspection**: Each pipeline stage can be inspected independently
2. **Visual Output**: Matplotlib figures saved to `data/figures/`
3. **Markdown Reports**: Human-readable format with tables
4. **Tabulate Library**: Clean table formatting
5. **Statistical Summary**: Mean, std, min, max for key metrics

## Quality Indicators

Good pipeline health shows:
- Alignment scores > 0.8
- 50-70% chunk retention after filtering
- Even distribution of term categories
- Consistent audio durations

## Example Insights

From typical runs:
- Most talks are 30-60 minutes
- ~60% of chunks contain uncommon terms
- Alignment quality varies with audio quality
- Recent talks have better transcription quality

## Future Improvements

1. Interactive dashboards
2. Automated quality alerts
3. Comparative analysis between runs
4. Training progress tracking
5. Model evaluation metrics integration