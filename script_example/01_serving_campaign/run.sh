set -e
: "${REPO_ROOT:?source setup_env.sh first}"
C=$REPO_ROOT/script_example/01_serving_campaign
python3 "$C/campaign.py" size
python3 "$C/campaign.py" nets
python3 "$C/campaign.py" smoke
python3 "$C/campaign.py" run
python3 "$C/campaign.py" table runs
