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
                checkout scm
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

        stage('Build image') {
            steps {
                sh '''
                    buildctl \
                        --addr tcp://buildkit:1234 \
                        build \
                        --frontend dockerfile.v0 \
                        --local context=. \
                        --local dockerfile=. \
                        --opt platform=linux/arm64 \
                        --output type=oci,dest=ai-sre-assistant.tar
                '''

                archiveArtifacts artifacts: 'ai-sre-assistant.tar',
                                fingerprint: true
            }
        }
    }

    post {
        always {
            deleteDir()
        }
    }
}