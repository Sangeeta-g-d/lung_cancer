from django.db import models

class CTScanImage(models.Model):
    image = models.ImageField(upload_to='scans/')
    result = models.CharField(max_length=50, blank=True, null=True)
    probability = models.FloatField(blank=True, null=True)