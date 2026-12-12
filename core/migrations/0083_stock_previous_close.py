from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("core", "0082_sellinstruction_topup"),
    ]

    operations = [
        migrations.AddField(
            model_name="stock",
            name="previous_close",
            field=models.DecimalField(
                blank=True, decimal_places=2, max_digits=10, null=True
            ),
        ),
    ]
