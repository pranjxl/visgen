from django.db import models


class DailyUsage(models.Model):
    """How many images each provider made on a UTC day. Keeps us inside free quotas."""

    date = models.DateField()
    provider = models.CharField(max_length=32)
    count = models.PositiveIntegerField(default=0)
    exhausted = models.BooleanField(default=False)  # provider told us the quota is gone

    class Meta:
        unique_together = ("date", "provider")

    def __str__(self):
        return f"{self.date} {self.provider}: {self.count}"
