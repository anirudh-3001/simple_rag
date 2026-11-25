from datetime import datetime


class JsonBuilder:

    def build_output(self, trends, date_range="7d", data_source=None, brand_or_product=None):
        output = {
            "industry": "Insurance",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "date_range": date_range,
            "data_source": data_source,
            "trends": trends,
        }
        if brand_or_product:
            output["brand_or_product"] = brand_or_product
        return output
