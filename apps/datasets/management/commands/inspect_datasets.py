"""Django management command to inspect datasets under Data/ and save a snapshot."""

from django.core.management.base import BaseCommand

from apps.datasets.services import run_dataset_inspection


class Command(BaseCommand):
    help = "Run read-only inspection on Data/ datasets and store summary in SQLite."

    def handle(self, *args, **options):
        run = run_dataset_inspection()
        self.stdout.write(
            self.style.SUCCESS(
                f"Inspection #{run.pk} completed: {run.total_files_inspected} files, "
                f"{run.preprocessed_rows_total:,} Italy preprocessed rows, "
                f"{run.morocco_daily_rows:,} Morocco daily rows."
            )
        )
