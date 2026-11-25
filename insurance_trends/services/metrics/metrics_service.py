class MetricsService:

    def calculate_volume(
        self,
        cluster_posts
    ):

        return len(cluster_posts)

    def calculate_engagement(
        self,
        cluster_posts
    ):

        return sum(
            post["engagement"]
            for post in cluster_posts
        )

    def calculate_growth_rate(
        self,
        current_volume,
        previous_volume
    ):

        if previous_volume == 0:

            return 100

        growth = (
            (
                current_volume
                -
                previous_volume
            )
            /
            previous_volume
        ) * 100

        return round(
            growth,
            2
        )