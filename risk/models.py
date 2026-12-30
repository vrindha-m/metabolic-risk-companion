from django.conf import settings
from django.db import models


class Assessment(models.Model):
    """One saved 'Calculate risk' run for a logged-in user (demo history)."""
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE,
                             related_name="assessments")
    created = models.DateTimeField(auto_now_add=True)
    score = models.FloatField()
    level = models.CharField(max_length=10)
    p_cvd = models.IntegerField()
    p_dia = models.IntegerField()
    burden_pct = models.IntegerField()
    query = models.TextField()  # the form values, so a past run can be reopened

    class Meta:
        ordering = ["-created", "-id"]

    def __str__(self):
        return f"{self.user} {self.level} {self.score:.3f}"
