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
                    script {
                        env.PUBLISHED_APP_SHA = sh(returnStdout: true, script: '''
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
                            --output "type=image,name=$image,push=true" >&2

                        printf 'Published image %s\\n' "$image" >&2
                        printf '%s\\n' "$commit_sha"
                        ''').trim()
                    }
                }
            }
        }

        stage('Update CD Repository') {
            when {
                allOf {
                    expression {
                        env.SCM_BRANCH == 'origin/main' &&
                            (!env.BRANCH_NAME || env.BRANCH_NAME == 'main') &&
                            env.PUBLISHED_APP_SHA
                    }
                    not { changeRequest() }
                    not { buildingTag() }
                }
            }
            steps {
                withCredentials([usernamePassword(
                    credentialsId: 'github-cd-credentials',
                    usernameVariable: 'CD_GITHUB_USERNAME',
                    passwordVariable: 'CD_GITHUB_TOKEN'
                )]) {
                    sh '''
                        set +x
                        set -eu
                        umask 077

                        cd_tmp=$(mktemp -d /tmp/ai-sre-cd.XXXXXXXXXX)
                        trap 'rm -rf -- "$cd_tmp"' EXIT
                        trap 'exit 129' HUP
                        trap 'exit 130' INT
                        trap 'exit 143' TERM
                        cd_repo="$cd_tmp/repo"
                        values_file=stands/dev/values.yaml

                        unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_SSL_NO_VERIFY
                        unset GIT_CONFIG_PARAMETERS GIT_TRACE GIT_TRACE_PACKET GIT_TRACE_CURL GIT_CURL_VERBOSE
                        unset GIT_TRACE2 GIT_TRACE2_EVENT GIT_TRACE2_PERF
                        export LC_ALL=C GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_COUNT=0
                        export GIT_TERMINAL_PROMPT=0 GIT_ASKPASS="$cd_tmp/askpass"
                        cat > "$GIT_ASKPASS" <<'SH'
#!/bin/sh
case "$1" in
    "Username for 'https://github.com':"*) printf '%s\\n' "$CD_GITHUB_USERNAME" ;;
    "Password for 'https://"*"@github.com':"*) printf '%s\\n' "$CD_GITHUB_TOKEN" ;;
    *) exit 1 ;;
esac
SH
                        chmod 700 "$GIT_ASKPASS"

                        git -c credential.helper= -c http.followRedirects=false clone \\
                            --template= --single-branch --branch main \\
                            https://github.com/Vitaliy2507/ai-sre-assistant-deploy.git "$cd_repo"
                        test "$(git -C "$cd_repo" symbolic-ref --quiet HEAD)" = refs/heads/main
                        values_mode=$(git -C "$cd_repo" ls-files --format='%(objectmode)' -- "$values_file")
                        test "$values_mode" = 100644

                        env -u CD_GITHUB_USERNAME -u CD_GITHUB_TOKEN .venv/bin/python app/gitops.py \\
                            "$cd_repo/$values_file" "$PUBLISHED_APP_SHA"
                        changes=$(git -C "$cd_repo" status --porcelain --untracked-files=all)
                        if [ -z "$changes" ]; then
                            printf 'DEV already uses application image %s\\n' "$PUBLISHED_APP_SHA"
                            exit 0
                        fi
                        test "$changes" = " M $values_file"
                        git -C "$cd_repo" diff --check
                        git -C "$cd_repo" add -- "$values_file"

                        GIT_AUTHOR_NAME='AI SRE CI Bot' GIT_COMMITTER_NAME='AI SRE CI Bot' \\
                        GIT_AUTHOR_EMAIL='ai-sre-ci-bot@users.noreply.github.com' \\
                        GIT_COMMITTER_EMAIL='ai-sre-ci-bot@users.noreply.github.com' \\
                            git -C "$cd_repo" -c core.hooksPath=/dev/null commit \\
                            -m "chore(dev): deploy ai-sre-assistant $PUBLISHED_APP_SHA"
                        git -C "$cd_repo" -c core.hooksPath=/dev/null \\
                            -c credential.helper= -c http.followRedirects=false push origin HEAD:refs/heads/main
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
