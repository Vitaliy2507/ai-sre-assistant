pipeline {
    agent {
        label 'python && linux && arm64'
    }

    options {
        timeout(time: 10, unit: 'MINUTES')
        skipDefaultCheckout()
        disableConcurrentBuilds()
    }

    stages {
        stage('Checkout') {
            steps {
                script {
                    def scmMetadata = checkout scm
                    env.SCM_BRANCH = scmMetadata?.GIT_BRANCH ?: ''
                    echo "SCM_BRANCH=${env.SCM_BRANCH ?: '(unset)'}"
                    echo "BRANCH_NAME=${env.BRANCH_NAME ?: '(unset)'}"
                    echo "CHANGE_ID=${env.CHANGE_ID ?: '(unset)'}"
                    echo "TAG_NAME=${env.TAG_NAME ?: '(unset)'}"
                }
            }
        }

        stage('Install dependencies') {
            steps {
                sh 'python3 -m venv --clear .venv'
                sh '.venv/bin/python -m pip install -r requirements.txt'
                sh '.venv/bin/python -m pip check'
            }
        }

        stage('Test') {
            steps {
                sh '.venv/bin/python -m pytest -q'
            }
        }

        stage('Build and publish image') {
            when {
                allOf {
                    expression { env.SCM_BRANCH == 'origin/main' }
                    not { changeRequest() }
                    not { buildingTag() }
                }
            }
            steps {
                withCredentials([usernamePassword(
                    credentialsId: 'ghcr-credentials',
                    usernameVariable: 'GHCR_USERNAME',
                    passwordVariable: 'GHCR_TOKEN'
                )]) {
                    sh '''
                        set +x
                        set -eu
                        umask 077

                        commit_sha=$(git rev-parse --verify HEAD)
                        image="ghcr.io/vitaliy2507/ai-sre-assistant:$commit_sha"

                        DOCKER_CONFIG=''
                        cleanup_docker_config() {
                            build_status=$?
                            case "$DOCKER_CONFIG" in
                                '') ;;
                                /tmp/ai-sre-ghcr.*/*)
                                    printf '%s\\n' 'Refusing to clean up an unexpected DOCKER_CONFIG path' >&2
                                    ;;
                                /tmp/ai-sre-ghcr.?*)
                                    if ! rm -rf -- "$DOCKER_CONFIG"; then
                                        printf '%s\\n' 'Failed to remove the temporary DOCKER_CONFIG directory' >&2
                                    fi
                                    ;;
                                *)
                                    printf '%s\\n' 'Refusing to clean up an unexpected DOCKER_CONFIG path' >&2
                                    ;;
                            esac
                            exit "$build_status"
                        }
                        trap cleanup_docker_config EXIT
                        trap 'exit 129' HUP
                        trap 'exit 130' INT
                        trap 'exit 143' TERM
                        DOCKER_CONFIG=$(mktemp -d /tmp/ai-sre-ghcr.XXXXXXXXXX)
                        export DOCKER_CONFIG

                        python3 - <<'PY'
import base64
import json
import os
from pathlib import Path

credentials = f"{os.environ['GHCR_USERNAME']}:{os.environ['GHCR_TOKEN']}"
auth = base64.b64encode(credentials.encode("utf-8")).decode("ascii")
config = Path(os.environ["DOCKER_CONFIG"]) / "config.json"
with config.open("x", encoding="utf-8") as file:
    json.dump({"auths": {"ghcr.io": {"auth": auth}}}, file)
PY
                        unset GHCR_USERNAME GHCR_TOKEN

                        buildctl \\
                            --addr tcp://buildkit:1234 \\
                            build \\
                            --frontend dockerfile.v0 \\
                            --local context=. \\
                            --local dockerfile=. \\
                            --opt platform=linux/arm64 \\
                            --output "type=image,name=$image,push=true"

                        printf 'Published image %s\\n' "$image"
                    '''
                }
            }
        }
    }

    post {
        always {
            deleteDir()
        }
    }
}
