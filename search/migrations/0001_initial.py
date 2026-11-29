import django.db.models.deletion
import pgvector.django
from django.db import migrations, models


def postgres_only(sql):
    def run(apps, schema_editor):
        if schema_editor.connection.vendor == "postgresql":
            schema_editor.execute(sql)
    return run


class Migration(migrations.Migration):
    initial = True
    dependencies = [("gallery", "0002_generatedimage_external_id_generatedimage_index_row")]

    operations = [
        # pgvector must exist before a vector column can be created. SQLite skips this.
        migrations.RunPython(postgres_only("CREATE EXTENSION IF NOT EXISTS vector"), migrations.RunPython.noop),
        migrations.CreateModel(
            name="ImageEmbedding",
            fields=[
                ("image", models.OneToOneField(
                    on_delete=django.db.models.deletion.CASCADE, primary_key=True,
                    related_name="embedding", serialize=False, to="gallery.generatedimage")),
                ("vector", pgvector.django.VectorField(dimensions=512)),
            ],
        ),
        migrations.RunPython(
            postgres_only(
                "CREATE INDEX IF NOT EXISTS search_embedding_hnsw "
                "ON search_imageembedding USING hnsw (vector vector_cosine_ops)"
            ),
            postgres_only("DROP INDEX IF EXISTS search_embedding_hnsw"),
        ),
    ]
