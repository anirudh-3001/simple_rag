from insurance_trends.services.clustering.group_clusters import group_clusters
from insurance_trends.services.insurance_rules.insurance_classifier import InsuranceClassifier
from insurance_trends.services.insurance_rules.taxonomy import TREND_MAPPING, TREND_LABELS


def get_classifier():
    """Returns the Laya classifier when USE_LAYA=true and it loads, else keywords."""
    from insurance_trends.services.insurance_rules.laya_classifier import load_laya_classifier
    laya = load_laya_classifier()
    return laya if laya is not None else InsuranceClassifier()


def classify_clusters(posts):

    classifier = get_classifier()
    grouped = group_clusters(posts)
    classifications = []

    for cluster_id, cluster_posts in grouped.items():

        category, confidence = classifier.classify_with_confidence(cluster_posts)

        classifications.append({
            "cluster_id": cluster_id,
            "category": category,
            "confidence": confidence,
            "trend_name": TREND_LABELS[category],
            "industry_tag": TREND_MAPPING[category]["industry_tag"],
            "trend_type": TREND_MAPPING[category]["trend_type"]
        })

    return classifications
