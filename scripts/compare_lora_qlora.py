from serviq.evaluation.compare_models import write_comparison_reports

if __name__ == "__main__":
    comparison = write_comparison_reports()
    print(f"Comparison generated with {len(comparison)} recorded metrics.")
